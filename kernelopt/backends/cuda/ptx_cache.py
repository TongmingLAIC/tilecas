"""Entry-scoped cache hints for existing PTX global accesses.

Cache hints preserve width, ordering, coherence, operands and predicate.
A separate explicit alignment promise enables adjacent scalar packing.
Parameter provenance is advisory and deliberately incomplete.
"""
from collections import Counter
import re

_NONCODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
_ACCESS = re.compile(
    r"^[ \t]*(?P<guard>@!?%[\w$]+[ \t]+)?"
    r"(?P<op>ld|st)\.global(?P<nc>\.nc)?(?P<l1>\.L1::no_allocate)?"
    r"(?P<width>(?:\.v(?P<lanes>[24]))?\.[busf](?P<bits>8|16|32|64))"
    r"(?P<args>[ \t]+[^;\n]+);(?=[ \t]*$)", re.M
)
_ASYNC = re.compile(
    r"^[ \t]*(?P<guard>@!?%[\w$]+[ \t]+)?"
    r"(?P<op>cp\.async)\.(?P<mode>ca|cg)\.shared(?P<cta>::cta)?\.global(?:\.L2::(?P<ahead>64|128|256)B)?"
    r"(?P<args>[ \t]+\[[^\]\n;]+\]\s*,\s*(?P<src>\[[^\]\n;]+\])\s*,\s*"
    r"(?P<size>4|8|16)(?:[ \t]*,[ \t]*[%\w$]+)?);(?=[ \t]*$)", re.M
)
_ADDRESS = re.compile(r"\[(%rd\d+)(?:\s*(?:\+\s*-?|-)\s*(?:0x[\da-fA-F]+|\d+))?\]")
_WIDTHS = (8, 16, 32, 64, 128)
_L2 = ("evict_last", "evict_first")
_L1 = (*_L2, "no_allocate", "evict_normal")
_OPTIONS = dict(loads=_L2, stores=_L2, l1_loads=_L1, l1_stores=_L1, prefetch=(64, 128, 256),
                async_copies=_L2, async_prefetch=(64, 128, 256))


def _mask(match):
    return re.sub(r"[^\n]", " ", match[0])


def module_parameters(text):
    """Ordinary PTX entry parameter declarations, in launch order."""
    code = _NONCODE.sub(_mask, text)
    signatures = {}
    for m in re.finditer(r"\.entry\s+([\w$.]+)\s*\(([^)]*)\)", code):
        signatures[m[1]] = tuple(".param " + " ".join(p.rstrip().rstrip(",").split())
                                 for p in m[2].split(".param")[1:])
    return signatures


_ENTRY_HEADER = re.compile(r"\.entry\s+([\w$.]+)\s*\([^)]*\)([^;{}]*)\{")


def retune_min_blocks(text, entry, count):
    """Change only the ptxas occupancy hint of one entry. Zero removes it."""
    if type(count) is not int or not 0 <= count <= 32:
        raise ValueError("Expected a minimum CTA target of 1..32, or 0 to remove it")
    headers = [m for m in _ENTRY_HEADER.finditer(_NONCODE.sub(_mask, text)) if m[1] == entry]
    if len(headers) != 1:
        raise ValueError(f"Expected one defined PTX entry {entry!r}")
    m = headers[0]
    head = m[2]
    tag = re.search(r"\.minnctapersm\s+(\d+)\b", head)
    if ".minnctapersm" in head and not tag:
        raise ValueError("Unrecognized .minnctapersm directive")
    if count and not re.search(r"\.(?:maxntid|reqntid)\b", head):
        raise ValueError("Supply an existing .maxntid or .reqntid thread bound")
    if count and ".maxnreg" in head:
        raise ValueError("Cannot combine .maxnreg with .minnctapersm")
    if tag:
        start, end = tag.span(1 if count else 0)
        return text[:m.start(2) + start] + (str(count) if count else "") + text[m.start(2) + end:]
    if not count:
        return text
    pos = m.end(2)
    return text[:pos] + f"\n.minnctapersm {count}\n" + text[pos:]


def launch_directives(text):
    """Static PTX launch constraints and compiler targets, by kernel."""
    code = _NONCODE.sub(_mask, text)
    result = {}
    for m in _ENTRY_HEADER.finditer(code):
        attrs = {}
        for tag in ("reqntid", "maxntid", "reqnctapercluster", "minnctapersm", "maxnreg"):
            match = re.search(r"\." + tag + r"\s+(\d+(?:\s*,\s*\d+){0,2})(?![\w])", m[2])
            if match:
                values = tuple(map(int, match[1].split(",")))
                attrs[tag] = values[0] if tag in ("minnctapersm", "maxnreg") else (values + (1, 1))[:3]
        if ".explicitcluster" in m[2]:
            attrs["explicitcluster"] = True
        result[m[1]] = attrs
    return result


def parameter_decls(text, entry):
    params = module_parameters(text)
    if entry not in params:
        raise ValueError(f"Missing PTX signature for {entry!r}")
    return params[entry]


def storage_sizes(declarations):
    """Minimum host storage per recognized scalar or by-value array."""
    sizes = []
    for decl in declarations:
        m = re.fullmatch(r"\.param (?:\.align \d+ )?\.[busf](8|16|32|64|128) [\w$]+(?:\s*\[\s*(\d+)\s*\])?", decl)
        sizes.append(int(m[1]) // 8 * int(m[2] or 1) if m else None)
    return tuple(sizes)


def map_slots(declarations):
    """Slots with a 128-byte by-value descriptor layout."""
    return tuple(i for i, decl in enumerate(declarations)
                 if re.match(r"\.param \.align (?:64|128) \.b8 [\w$]+\s*\[\s*128\s*\]", decl))


def _origins(signature, body):
    """Trace nvcc single-assignment bases, including complete selp merges."""
    params = {}
    for i, decl in enumerate(signature.split(".param")[1:]):
        m = re.match(r"\s+\.[bus]64\s+([\w$]+)\s*[,)]", decl)
        if m:
            params[m[1]] = i
    # Addresses of grid-constant tiled descriptors appear as mov of a
    # parameter symbol followed by cvta.param, not a load of its contents.
    maps = {}
    for i, decl in enumerate(signature.split(".param")[1:]):
        m = re.match(r"\s+\.align (?:64|128) \.b8 ([\w$]+)\s*\[128\]", decl)
        if m:
            maps[m[1]] = i
    # Accept two definitions only for a simple nvcc if/else join. Both
    # alternatives must be identifiable base + offset expressions.
    joins = {}
    branch = re.compile(r"\s*bra(?:\.uni)?\s+([\w$]+);\s*([\w$]+):")
    label = re.compile(r"\s*([\w$]+):")
    counts = Counter(re.findall(r"^[ \t]*(?:@!?%[\w$]+\s+)?[\w.]+\s+(%rd\d+)\s*,", body, re.M))
    # Also recognize the common hand-PTX idiom where a widened byte
    # offset register is immediately overwritten with the final pointer.
    # Never publish an ambiguous register as an offset in that case.
    widened = {}
    bases, offsets = {}, set()
    for m in re.finditer(r"^[ \t]*([\w.]+)[ \t]+(%rd\d+)\s*,\s*([^;\n]+);", body, re.M):
        op, dst, args = m.groups()
        src = [s.strip() for s in args.split(",")]
        if counts[dst] == 2 and re.fullmatch(r"(?:mul\.wide|cvt\.[us]64)\.[us]32", op):
            widened[dst] = m.end()
        if counts[dst] != 1 and not (counts[dst] == 2 and op in ("add.s64", "add.u64")):
            continue
        if re.fullmatch(r"ld\.param\.[bus]64", op):
            name = re.fullmatch(r"\[([\w$]+)\]", src[0])
            if name and name[1] in params:
                bases[dst] = (params[name[1]],)
        elif op in ("mov.b64", "mov.u64") and src[0] in maps:
            bases[dst] = (maps[src[0]],)
        elif re.fullmatch(r"(?:mov|cvta\.param|cvta\.to\.global)\.[bus]64", op) and src[0] in bases:
            bases[dst] = bases[src[0]]
        elif re.fullmatch(r"(?:mul\.wide|cvt\.[us]64)\.[us]32", op):
            offsets.add(dst)
        elif op in ("shl.b64", "shr.s64", "shr.u64", "neg.s64") and src[0] in offsets:
            offsets.add(dst)
        elif op in ("and.b64", "or.b64", "xor.b64", "mul.lo.s64", "mul.lo.u64",
                    "sub.s64", "sub.u64") and len(src) == 2:
            if all(x in offsets or re.fullmatch(r"-?(?:0x[\da-fA-F]+|\d+)", x) for x in src):
                offsets.add(dst)
        elif re.fullmatch(r"add\.[us]64", op) and len(src) == 2:
            if dst in widened and not body[widened[dst]:m.start()].strip():
                for base, offset in (src, src[::-1]):
                    if offset == dst and base in bases:
                        bases[dst] = bases[base]
                continue
            for base, offset in (src, src[::-1]):
                if offset in offsets or re.fullmatch(r"-?(?:0x[\da-fA-F]+|\d+)", offset):
                    if counts[dst] == 1:
                        if base in bases:
                            bases[dst] = bases[base]
                        elif base in offsets:
                            offsets.add(dst)
                    elif base in bases:
                        jump = branch.match(body, m.end())
                        join = label.match(body, m.end())
                        if jump:
                            joins[dst] = (jump[1], bases[base], jump.end())
                        elif join and dst in joins:
                            name, left, start = joins[dst]
                            middle = body[start:m.start()]
                            if name == join[1] and not re.search(r"(?m)^\s*[\w$]+:|\bbra\b|%rd\d+\b(?=\s*\])", middle):
                                bases[dst] = tuple(sorted(set(left + bases[base])))
        elif re.fullmatch(r"mad\.wide\.[us]32", op) and len(src) == 3 and src[2] in bases:
            bases[dst] = bases[src[2]]
        elif re.fullmatch(r"selp\.[bus]64", op) and len(src) == 3 and all(s in bases for s in src[:2]):
            bases[dst] = tuple(sorted(set(bases[src[0]] + bases[src[1]])))
    return bases


def _entry_region(text, entry):
    code = _NONCODE.sub(_mask, text)
    start = re.search(r"\.entry\s+" + re.escape(entry) + r"\s*\(", code)
    if not start:
        raise ValueError(f"Missing PTX entry {entry!r}")
    opening = code.find("{", start.end())
    if opening < 0 or ";" in code[start.end():opening]:
        raise ValueError(f"Missing body for PTX entry {entry!r}")
    depth = 1
    for brace in re.finditer(r"[{}]", code[opening + 1:]):
        depth += 1 if brace[0] == "{" else -1
        if depth == 0:
            end = opening + 1 + brace.start()
            break
    else:
        raise ValueError(f"Unclosed PTX entry {entry!r}")
    bases = _origins(code[start.end():opening], code[opening + 1:end])
    return code, opening + 1, end, bases


def _sites(text, entry, *, async_only=False):
    code, begin, end, bases = _entry_region(text, entry)
    if async_only:
        for m in _ASYNC.finditer(code, begin, end):
            if text[m.start():m.end()] != m[0]:
                continue
            base = _ADDRESS.fullmatch(m["src"])
            yield m, int(m["size"]) * 8, bases.get(base[1], ()) if base else ()
        return
    for m in _ACCESS.finditer(code, begin, end):
        width = int(m["lanes"] or 1) * int(m["bits"])
        if width not in _WIDTHS or text[m.start():m.end()] != m[0]:
            continue
        if m["op"] == "ld":
            payload, _, addr = m["args"].rpartition(",")
        elif not m["nc"]:
            addr, _, payload = m["args"].partition(",")
        else:
            continue
        if not re.fullmatch(r"\s*\[[^]]+\]\s*", addr):
            continue
        if not re.fullmatch(r"\{[^}]+\}" if m["lanes"] else r"%?[\w$]+", payload.strip()):
            continue
        base = _ADDRESS.fullmatch(addr.strip())
        yield m, width, bases.get(base[1], ()) if base else ()


def _check_width(width):
    if isinstance(width, str) and width == "all":
        return
    if type(width) is not int or width not in _WIDTHS:
        raise ValueError(f"width must be one of {_WIDTHS} bits or all")


def access_sites(text, entry, *, combined=False, async_only=False):
    """Indices restart per direction and total width. params lists possible ABI slots."""
    result = {w: {"loads": [], "stores": []} for w in (("all",) if combined else _WIDTHS)}
    if async_only:
        result = {w: {"async_copies": []} for w in result}
    counts = Counter()
    files = dict(re.findall(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', text, re.M))
    directives = re.compile(r"^\s*(?:\.visible\s+)?(?:\.entry\s+|\.loc\s+(\d+)\s+(\d+)\s+)", re.M)
    pos, lineno, location = 0, 1, None
    for match, width, params in _sites(text, entry, async_only=async_only):
        lineno += text.count("\n", pos, match.start())
        for directive in directives.finditer(match.string, pos, match.start()):
            file_id, line = directive.groups()
            location = None if not file_id else f"{files.get(file_id, file_id)}:{line}"
        pos = match.start()
        direction = "async_copies" if async_only else ("loads" if match["op"] == "ld" else "stores")
        key = "all" if combined else width
        group = result[key][direction]
        local = counts[key, direction, params] if params else None
        counts[key, direction, params] += 1
        group.append(dict(width=width, index=len(group), operand_index=local,
                          param=params[0] if len(params) == 1 else None,
                          params=list(params), ptx_line=lineno, location=location, instruction=match[0].strip()))
    return result


def vector_sites(text, entry, *, width=128):
    _check_width(width)
    return access_sites(text, entry, combined=width == "all")[width]


def async_sites(text, entry, *, width=128):
    _check_width(width)
    return access_sites(text, entry, combined=width == "all", async_only=True)[width]["async_copies"]


def _select(sites, width, *, loads=None, stores=None, no_allocate=False,
            async_copies=None, async_prefetch=None,
            l1_loads=None, l1_stores=None, prefetch=None, by_param=None):
    _check_width(width)
    if type(no_allocate) is not bool:
        raise TypeError("no_allocate must be a boolean")
    choices = {}

    def select(name, spec, params=None):
        if name not in _OPTIONS:
            raise ValueError(f"Unknown cache hint {name!r}")
        op = "cp.async" if name.startswith("async_") else ("st" if name.endswith("stores") else "ld")
        matches = [m for m, w, p in sites if (width == "all" or w == width) and m["op"] == op and (params is None or p == params)]
        mapping = spec if isinstance(spec, dict) else dict.fromkeys(range(len(matches)), spec)
        if not mapping or not matches:
            available = sorted({w for m, w, p in sites if m["op"] == op and (params is None or p == params)})
            raise ValueError(f"No eligible {op} selected for {name} (width={width}, params={params}). "
                             f"Available widths: {available}. Check vector_sites.")
        for index, value in mapping.items():
            if type(index) is not int or not 0 <= index < len(matches):
                raise ValueError(f"Invalid {name} site {index!r} ({len(matches)} matches, params={params})")
            if type(value) is not type(_OPTIONS[name][0]) or value not in _OPTIONS[name]:
                raise ValueError(f"{name} must be one of {_OPTIONS[name]}")
            choice = choices.setdefault(matches[index], {})
            if choice.setdefault(name, value) != value:
                raise ValueError(f"Conflicting {name} policies")

    for name, spec in dict(loads=loads, stores=stores, l1_loads=l1_loads, l1_stores=l1_stores,
                           prefetch=prefetch, async_copies=async_copies, async_prefetch=async_prefetch).items():
        if spec is not None:
            select(name, spec)
    if by_param is not None:
        if not isinstance(by_param, dict) or not by_param:
            raise ValueError("by_param requires a nonempty dict")
        for param, policies in by_param.items():
            params = param if isinstance(param, tuple) else (param,)
            if (not params or any(type(i) is not int or i < 0 for i in params)
                    or tuple(sorted(set(params))) != params or not isinstance(policies, dict) or not policies):
                raise ValueError("by_param maps ABI slots or sorted tuples of distinct slots to policy dicts")
            local = dict(policies)
            bypass = local.pop("no_allocate", False)
            if type(bypass) is not bool:
                raise TypeError("no_allocate must be a boolean")
            if not local or (bypass and not {"loads", "stores"}.intersection(local)):
                raise ValueError("Operand no_allocate requires an L2 selection on that operand")
            for name, spec in local.items():
                select(name, spec, params)
                if bypass and name in ("loads", "stores"):
                    indices = dict.fromkeys(spec, "no_allocate") if isinstance(spec, dict) else "no_allocate"
                    select("l1_" + name, indices, params)
    if not choices:
        raise ValueError(f"Select at least one {width}-bit cache hint")
    if no_allocate:
        selected = [c for c in choices.values() if "loads" in c or "stores" in c]
        if not selected:
            raise ValueError("no_allocate modifies L2 selections. Use l1_loads or l1_stores for L1 alone.")
        for choice in selected:
            name = "l1_loads" if "loads" in choice else "l1_stores"
            if choice.setdefault(name, "no_allocate") != "no_allocate":
                raise ValueError("Conflicting L1 policies")
    return choices


def annotate(text, entry, *, by_entry=None, **policies):
    """Edit one symbol or apply per-symbol policies to a common PTX module."""
    if "%tilecas_l2" in text:
        raise ValueError("Start each policy variant from the original PTX")
    if by_entry is None:
        return _annotate_entry(text, entry, **policies)
    if policies or not isinstance(by_entry, dict) or not by_entry:
        raise ValueError("Use by_entry alone with a nonempty symbol mapping")
    for symbol, selectors in by_entry.items():
        if not isinstance(symbol, str) or not symbol or not isinstance(selectors, dict):
            raise ValueError("Expected entry names mapped to cache selector dictionaries")
        text = _annotate_entry(text, symbol, **selectors)
    return text


def _annotate_entry(text, entry, *, width=128, by_width=None, pack_aligned=None, bulk=None, **policies):
    _check_width(width)
    if bulk is not None:
        text = _annotate_bulk(text, entry, bulk)
        if pack_aligned is None and by_width is None and not policies:
            return text
    if pack_aligned is not None:
        text = pack_aligned_sites(text, entry, pack_aligned)
        if by_width is None and not policies:
            return text
    if by_width is None:
        by_width = {width: policies}
    elif width != 128 or policies or not isinstance(by_width, dict) or not by_width:
        raise ValueError("Use by_width alone with a nonempty mapping of widths to policies")
    if "all" in by_width and len(by_width) > 1:
        raise ValueError("Use width=all or individual widths exclusively")
    sites = list(_sites(text, entry))
    if "cp.async." in text:
        sites.extend(_sites(text, entry, async_only=True))
        sites.sort(key=lambda row: row[0].start())
    choices = {}
    for bits, spec in by_width.items():
        if not isinstance(spec, dict):
            raise ValueError("Each width needs a dictionary of cache selectors")
        choices.update(_select(sites, bits, **spec))

    pieces, pos = [], 0
    for m, _, _ in sites:
        if m not in choices:
            continue
        copy = m["op"] == "cp.async"
        group = "async_copies" if copy else ("loads" if m["op"] == "ld" else "stores")
        choice = choices[m]
        if copy:
            op = f"cp.async.{m['mode']}.shared{m['cta'] or ''}.global"
            hint, type_suffix = "", ""
        else:
            op = f"{m['op']}.global{m['nc'] or ''}"
            l1 = choice.get("l1_" + group)
            hint = ".L1::" + l1 if l1 else m["l1"] or ""
            type_suffix = m["width"]
        prefix, suffix = "", ";"
        if group in choice:
            prefix = ("{ .reg .b64 %tilecas_l2; "
                      f"createpolicy.fractional.L2::{choice[group]}.b64 %tilecas_l2, 1.0;\n\t  ")
            hint += ".L2::cache_hint"
            suffix = ", %tilecas_l2; }"
        prefetch = choice.get("async_prefetch" if copy else "prefetch")
        if copy and not prefetch:
            prefetch = m["ahead"]
        if prefetch:
            hint += f".L2::{prefetch}B"
        pieces.extend([text[pos:m.start()], f"\t{prefix}{m['guard'] or ''}{op}"
                       f"{hint}{type_suffix}{m['args']}{suffix}"])
        pos = m.end()
    return "".join([*pieces, text[pos:]])


def _scalar_operand(m):
    if m["lanes"]:
        return None
    reg, addr = (arg.strip() for arg in m["args"].split(",", 1))
    if m["op"] == "st":
        reg, addr = addr, reg
    # Avoid interpreting PTX octal displacements as decimal.
    base = re.fullmatch(r"\[(%rd\d+)(?:\s*\+\s*(0|[1-9]\d*))?\]", addr)
    if not base or not re.fullmatch(r"%[\w$]+", reg) or reg == base[1]:
        return None
    return base[1], int(base[2] or 0), reg, addr


def _packs(text, entry):
    """Greedy disjoint runs. Do not move instructions across any other code."""
    sites = list(_sites(text, entry))
    i = 0
    while i < len(sites):
        m, bits, slots = sites[i]
        first = _scalar_operand(m)
        i += 1
        if first is None:
            continue
        base, displacement, reg, addr = first
        regs = [reg]
        last = m
        for other, _, _ in sites[i:i + (1 if bits == 64 else 3)]:
            if text[last.end():other.start()].strip():
                break
            if any(m[k] != other[k] for k in ("op", "width", "guard", "l1", "nc")):
                break
            operand = _scalar_operand(other)
            if not operand or operand[:2] != (base, displacement + len(regs) * (bits // 8)):
                break
            if m["op"] == "ld" and operand[2] in regs:
                break
            regs.append(operand[2])
            last = other
        n = 4 if len(regs) == 4 else 2
        if len(regs) < n:
            continue
        i += n - 1
        op = f"{m['op']}.global{m['nc'] or ''}{m['l1'] or ''}.v{n}{m['width']}"
        vector = "{" + ", ".join(regs[:n]) + "}"
        args = f"{vector}, {addr}" if m["op"] == "ld" else f"{addr}, {vector}"
        instruction = f"{m['guard'] or ''}{op} {args};"
        yield m.start(), sites[i - 1][0].end(), bits * n // 8, slots, instruction


def pack_sites(text, entry):
    """Report candidate vectors. The caller must prove alignment for every lane."""
    pos, line = 0, 1
    result = []
    for start, _, size, slots, instruction in _packs(text, entry):
        line += text.count("\n", pos, start)
        pos = start
        result.append(dict(index=len(result), ptx_line=line, params=list(slots),
                           alignment_bytes=size, instruction=instruction))
    return result


def pack_aligned_sites(text, entry, indices):
    """Join only caller-certified, naturally aligned, race-free vector accesses."""
    if not isinstance(indices, (list, tuple)) or not indices or any(type(i) is not int for i in indices):
        raise ValueError("pack_aligned requires a nonempty list of pack_sites indices")
    choices = set(indices)
    if len(choices) != len(indices):
        raise ValueError("Duplicate pack_aligned index")
    pieces, pos = [], 0
    for i, (start, end, _, _, instruction) in enumerate(_packs(text, entry)):
        if i in choices:
            choices.remove(i)
            pieces.extend([text[pos:start], "\t" + instruction])
            pos = end
    if choices:
        raise ValueError(f"Unknown pack_sites indices {sorted(choices)} for {entry}")
    return "".join([*pieces, text[pos:]])


# Simple, one-line Hopper raw bulk and tiled copies only. No reduction,
# multicast or im2col forms. The optional policy is the final operand.
_BULK = re.compile(
    r"^[ \t]*(?P<guard>@!?%[\w$]+[ \t]+)?"
    r"(?P<opcode>cp\.async\.bulk(?:\.tensor\.(?P<rank>[1-5])d)?\."
    r"(?:(?P<load>shared::(?:cluster|cta)\.global\.mbarrier::complete_tx::bytes)"
    r"|global\.shared::cta\.bulk_group))(?P<hint>\.L2::cache_hint)?"
    r"(?P<args>[ \t]+(?P<dst>\[[^;\n\]]+\])\s*,\s*(?P<src>\[[^;\n\]]+\])"
    r"(?:[ \t]*,[ \t]*(?:\[[^;\n\]]+\]|[\w%$]+))*)[ \t]*;[ \t]*$", re.M
)


def _bulk_sites(text, entry):
    code, begin, end, bases = _entry_region(text, entry)
    for m in _BULK.finditer(code, begin, end):
        if text[m.start():m.end()] != m[0]:
            continue
        op = "loads" if m["load"] else "stores"
        addr = m["src"] if m["load"] else m["dst"]
        base = re.match(r"\[\s*(%rd\d+)\s*,", addr) if m["rank"] else _ADDRESS.fullmatch(addr)
        params = bases.get(base[1], ()) if base else ()
        args = m["args"]
        if m["hint"]:
            args, _, policy = args.rpartition(",")
            if not re.fullmatch(r"%[\w$]+|(?:0x[\da-fA-F]+|\d+)", policy.strip()):
                continue
        yield m, op, params, args


def bulk_sites(text, entry):
    """Index raw bulk and tiled global transfers separately by direction."""
    sites = dict(loads=[], stores=[])
    counts = Counter()
    pos, line = 0, 1
    for m, op, params, _ in _bulk_sites(text, entry):
        line += text.count("\n", pos, m.start())
        pos = m.start()
        operand_index = counts[op, params] if len(params) == 1 else None
        counts[op, params] += 1
        sites[op].append(dict(index=len(sites[op]), operand_index=operand_index,
                              rank=int(m["rank"] or 0), params=list(params),
                              hinted=bool(m["hint"]), ptx_line=line, instruction=m[0].strip()))
    return sites


def _annotate_bulk(text, entry, spec):
    """Explicitly set or remove the eviction hint while keeping all transfer operands."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError("bulk requires loads, stores or by_param selectors")
    sites = list(_bulk_sites(text, entry))
    choices = {}

    def choose(op, value, slot=None):
        if op not in ("loads", "stores"):
            raise ValueError(f"Unknown bulk selector {op!r}")
        found = [m for m, direction, params, _ in sites
                 if direction == op and (slot is None or params == (slot,))]
        mapping = value if isinstance(value, dict) else dict.fromkeys(range(len(found)), value)
        if not mapping or not found:
            raise ValueError(f"No eligible bulk {op} for slot {slot} in {entry}")
        for i, policy in mapping.items():
            if type(i) is not int or not 0 <= i < len(found):
                raise ValueError(f"Invalid bulk {op} index {i!r} for {len(found)} sites")
            if policy not in (*_L2, "default"):
                raise ValueError("Choose evict_first, evict_last or default for bulk transfers")
            if choices.setdefault(found[i], policy) != policy:
                raise ValueError("Conflicting bulk cache policies")

    for key, val in spec.items():
        if key != "by_param":
            choose(key, val)
            continue
        if not isinstance(val, dict) or not val:
            raise ValueError("bulk by_param requires a nonempty slot mapping")
        for slot, selections in val.items():
            if type(slot) is not int or slot < 0 or not isinstance(selections, dict) or not selections:
                raise ValueError("Expected an ABI slot mapped to bulk loads or stores")
            for op, policy in selections.items():
                choose(op, policy, slot)

    pieces, pos = [], 0
    for m, _, _, args in sites:
        if m not in choices:
            continue
        policy = choices[m]
        op = (m["guard"] or "") + m["opcode"]
        if policy == "default":
            instruction = op + args + ";"
        else:
            instruction = ("{ .reg .b64 %tilecas_l2; "
                           f"createpolicy.fractional.L2::{policy}.b64 %tilecas_l2, 1.0;\n\t  "
                           f"{op}.L2::cache_hint{args}, %tilecas_l2;\n\t}}")
        pieces.extend([text[pos:m.start()], "\t" + instruction])
        pos = m.end()
    return "".join([*pieces, text[pos:]])
