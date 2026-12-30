"""Apply verified, size-preserving edits to Hopper cubin instructions."""

import re
import struct
import subprocess


SECTION = re.compile(r"^\s*\.section\s+\.text\.([^,\s]+),")
INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(.+?);\s*/\* (0x[0-9a-f]+) \*/")
HIGH_WORD = re.compile(r"\s*/\* (0x[0-9a-f]+) \*/\s*$")
LOCAL_LABEL = re.compile(r"^\.L[^:]*:")
REGISTER = r"R(?:[0-9]+|Z)"
ALU = re.compile(rf"^(FADD|FMUL|FFMA|MOV)\s+({REGISTER}),\s*(.*)$")
STALL = 0xf << 41
SCHEDULING = ((1 << 23) - 1) << 41


def instructions(text, entry):
    selected = False
    block = 0
    result = {}
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if match := SECTION.match(line):
            selected = match[1] == entry
        if not selected:
            continue
        if LOCAL_LABEL.match(line.strip()):
            block += 1
        if match := INSTRUCTION.match(line):
            high = HIGH_WORD.fullmatch(lines[index + 1])
            if high is None:
                raise ValueError("Expected Hopper 128-bit instruction encoding")
            result[int(match[1], 16)] = (match[2].strip(), int(match[3], 16), int(high[1], 16), block)
    if not result:
        raise ValueError(f"No disassembled instructions for {entry}")
    return result


def section_offset(cubin, entry):
    sections = subprocess.check_output(["readelf", "-SW", str(cubin)], text=True)
    row = re.search(rf"^\s*\[\s*\d+\]\s+\.text\.{re.escape(entry)}\s+PROGBITS"
                    r"\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)\b", sections, re.M)
    if row is None:
        raise ValueError(f"Missing ELF section .text.{entry}")
    return int(row[1], 16), int(row[2], 16)


def alu_registers(text):
    match = ALU.fullmatch(text)
    if match is None or match[2] == "RZ":
        raise ValueError("This edit requires an unpredicated scalar MOV, FADD, FMUL or FFMA")
    reads = set()
    for operand in match[3].split(","):
        operand = operand.strip()
        if not re.fullmatch(rf"-?(?:{REGISTER}|0x[0-9a-f]+|[0-9]+(?:\.[0-9]*)?)", operand):
            raise ValueError(f"Unsupported operand in SASS edit: {operand}")
        if re.fullmatch(REGISTER, operand.lstrip("-")) and operand.lstrip("-") != "RZ":
            reads.add(operand.lstrip("-"))
    return match[1], match[2], reads


def swap_pair(first, second):
    a_op, a_write, a_read = alu_registers(first[0])
    b_op, b_write, b_read = alu_registers(second[0])
    if (a_op != b_op or first[3] != second[3]
            or a_write == b_write or a_write in b_read or b_write in a_read
            or (first[2] & SCHEDULING) != (second[2] & SCHEDULING)
            or (first[2] >> 58) != 0 or (first[2] & STALL) >> 41 < 8):
        raise ValueError("The swap requires independent same-opcode instructions in one basic block, "
                         "with identical scheduling fields, no operand reuse and at least eight stall cycles")
    return second[1:3], first[1:3]


def patch(parent, output, entry, arch, edits, disassemble):
    if arch not in {"sm_90", "sm_90a"}:
        raise ValueError("SASS edits require a Hopper target")
    original = instructions(disassemble(parent), entry)
    offset, size = section_offset(parent, entry)
    data = bytearray(parent.read_bytes())
    expected = {}
    for edit in edits:
        address = int(edit["offset"], 0)
        if edit["op"] == "swap":
            peer = address + 16
            first, second = original[address], original[peer]
            a, b = swap_pair(first, second)
            changes = {address: (a, second[0]), peer: (b, first[0])}
        elif edit["op"] == "stall":
            text, low, high, _ = original[address]
            alu_registers(text)
            stall = (high & STALL) >> 41
            cycles = edit["cycles"]
            if type(cycles) is not int or not stall < cycles <= 15:
                raise ValueError("Stall edits may increase the encoded delay up to 15 cycles")
            changes = {address: ((low, (high & ~STALL) | (cycles << 41)), text)}
        else:
            raise ValueError(f"Unsupported SASS edit: {edit['op']}")
        for position, (words, assembly) in changes.items():
            begin = offset + position
            if (position in expected or position % 16 or not 0 <= position <= size - 16
                    or tuple(struct.unpack_from("<QQ", data, begin)) != original[position][1:3]):
                raise ValueError(f"Overlapping or invalid cubin instruction at {position:#x}")
            struct.pack_into("<QQ", data, begin, *words)
            expected[position] = (assembly, *words)
    output.write_bytes(data)
    observed = instructions(disassemble(output), entry)
    for position, instruction in expected.items():
        if observed[position][:3] != instruction:
            raise ValueError(f"Patched instruction did not round-trip at {position:#x}")


def memory_schedule(decoded, arch):
    """Static issue order and nearest local Hopper wait. No CFG or cycle model.

    The same barrier may cover several producers. Clear it at the first
    encoded wait and stop tracking at labels or control transfers.
    """
    hopper = arch in ("sm_90", "sm_90a")
    accesses, spans = [], []
    pending = {}
    block = None
    span = {}
    group_mma = 0
    for index, (pc, (text, _, high, label)) in enumerate(decoded.items()):
        words = text.split()
        opcode = words[int(words[0].startswith("@"))]
        op = opcode.split(".")[0]
        if label != block:
            block = label
            pending.clear()
        if hopper:
            wait = (high >> 52) & 63
            for slot in tuple(pending):
                if wait & (1 << slot):
                    if span and "first_load_wait" not in span:
                        span.update(first_load_wait=hex(pc), loads_before_wait=span["loads"])
                    for start, access in pending.pop(slot):
                        access.update(wait_pc=hex(pc), wait_op=opcode, intervening=index - start - 1)
        if not span:
            span = dict(start=hex(pc), loads=0, stores=0, async_copies=0, mma=0, loads_before_store=0,
                        branches=0, shuffles=0, shared_loads=0, shared_stores=0,
                        tma_loads=0, tma_stores=0, bulk_loads=0, bulk_stores=0, wg_waits=0)
        if op in ("BRA", "BRX", "JMP", "JMX"):
            span["branches"] += 1
        elif op == "SHFL":
            span["shuffles"] += 1
        elif op in ("LDS", "LDSM"):
            span["shared_loads"] += 1
        elif op in ("STS", "STSM"):
            span["shared_stores"] += 1
        elif op in ("UTMALDG", "TMALDG"):
            span["tma_loads"] += 1
        elif op in ("UTMASTG", "TMASTG"):
            span["tma_stores"] += 1
        elif opcode.startswith(("UBLKCP.S.G", "BLKCP.S.G")):
            span["bulk_loads"] += 1
        elif opcode.startswith(("UBLKCP.G.S", "BLKCP.G.S")):
            span["bulk_stores"] += 1
        elif opcode.startswith("WARPGROUP.DEPBAR"):
            span["wg_waits"] += 1
            span.setdefault("mma_between_waits", []).append(group_mma)
            depth = re.search(r"WARPGROUP\.DEPBAR\.LE\s+gsb\d+,\s*(0x[0-9a-f]+|\d+)\s*$", text)
            span.setdefault("wg_wait_keep", []).append(int(depth[1], 0) if depth else None)
            group_mma = 0
            if "first_mma" in span and "first_wg_wait" not in span:
                span.update(first_wg_wait=hex(pc), tma_before_wait=span["tma_loads"])
        if op in ("LDG", "STG", "LDGSTS"):
            access = dict(pc=hex(pc), instruction=text)
            accesses.append(access)
            if op == "LDG":
                span["loads"] += 1
                if not span["stores"]:
                    span["loads_before_store"] += 1
                slot = (high >> 46) & 7
                if hopper and slot < 6:
                    access.update(write_barrier=slot, wait_pc=None)
                    pending.setdefault(slot, []).append((index, access))
            elif op == "STG":
                span["stores"] += 1
            else:
                span["async_copies"] += 1
        elif op in ("HMMA", "IMMA", "DMMA", "HGMMA", "QGMMA", "IGMMA"):
            if not span["mma"]:
                span.update(first_mma=hex(pc), loads_before_mma=span["loads"],
                            tma_before_mma=span["tma_loads"])
            span["mma"] += 1
            if op in ("HGMMA", "QGMMA", "IGMMA"):
                group_mma += 1
        if op in ("BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BSYNC"):
            pending.clear()
        if op in ("BAR", "BARWARPSYNC", "UCGABAR_WAIT", "CGABAR_WAIT"):
            group_mma = 0
            spans.append(dict(**span, barrier=hex(pc), barrier_op=opcode))
            span = {}
    if span and any(v for k, v in span.items() if k not in ("start", "branches")):
        spans.append(dict(**span, barrier=None))
    return dict(global_accesses=accesses, barrier_spans=spans)


def compare_instructions(parent, candidate, arch):
    """Compare decoded words at matching PCs, including scheduling bits.

    A moved instruction counts as a change. Equal words do not prove equal
    launch settings, relocations, shared layouts, or constant data.
    """
    from collections import Counter

    def opcodes(decoded):
        counts = Counter()
        for instruction, *_ in decoded.values():
            tokens = instruction.split()
            counts[tokens[int(tokens[0].startswith("@"))]] += 1
        return counts

    old, new = opcodes(parent), opcodes(candidate)
    changes = {op: new[op] - old[op] for op in sorted(old.keys() | new.keys()) if new[op] != old[op]}
    pcs = sorted(pc for pc in parent.keys() | candidate.keys()
                 if pc not in parent or pc not in candidate or parent[pc][1:3] != candidate[pc][1:3])
    result = dict(parent_count=len(parent), candidate_count=len(candidate),
                  same_instruction_words=not pcs, changed_pcs=len(pcs), opcode_delta=changes)
    if pcs:
        start = pcs[0]
        def describe(entry):
            if start not in entry:
                return None
            asm, low, high, _ = entry[start]
            return dict(instruction=asm, low=hex(low), high=hex(high))
        result["first_difference"] = dict(pc=hex(start), parent=describe(parent), candidate=describe(candidate))
    if arch in ("sm_90", "sm_90a"):
        result["scheduling_only_pcs"] = sum(
            pc in parent and pc in candidate and parent[pc][1] == candidate[pc][1]
            and not ((parent[pc][2] ^ candidate[pc][2]) & ~SCHEDULING) for pc in pcs
        )
    return result
