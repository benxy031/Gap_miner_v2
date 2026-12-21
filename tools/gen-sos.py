#!/usr/bin/env python3
"""Generates gpu/sos40_generated.cuh: the SOS Montgomery core of the Riecoin test, as inline PTX.

Why PTX: a fully unrolled 40-limb schoolbook product written as C++ loops makes nvcc 12.4 crash in the
NVVM front end as soon as it sits inside a loop, and the fallbacks either spill the accumulator arrays
to local memory (-Xcicc -O1: 976 bytes of stack) or lose the register residency. Inline PTX is opaque
to that optimiser, ptxas allocates the virtual registers, and the kernel keeps 0 bytes of stack.

The carry scheme is the part that has to be right. A running carry register cannot work: one row puts
40 high halves into it, which overflows. What works is to let the carry thread through the accumulator
itself, two instructions per product:

	mad.lo.cc   acc[k],   a, b, acc[k]	acc[k] += lo(a*b), carry out
	madc.hi.cc  acc[k+1], a, b, acc[k+1]	acc[k+1] += hi(a*b) + carry, carry out

so a product occupies two consecutive words and hands its carry to the next instruction. That is exact
only while the products that follow in the chain sit **two positions apart**, or the next low half
would land on the word the previous high half just wrote. One row's products land one position apart,
so they are split by the parity of their position into two accumulators, P and Q, which are two
independent carry chains. That split is also where the instruction level parallelism comes from: at
202 registers a thread and 128 threads a block the SM only holds 8 warps, so the two chains and the
four accumulator-independent instructions are all the latency hiding there is. Merging P and Q at the
end is one 82 word carry chain, and Q's registers are then dead.

The squaring is triangular: a square needs only the upper triangle (820 products instead of 1600),
built as 2*U + D, with U the strict upper triangle and D the diagonal, so doubling the off-diagonal
terms costs one left shift of the accumulated product instead of a second pass over the products.

Montgomery by SOS (Koc et al., "Analyzing and comparing Montgomery multiplication algorithms"):
product into acc[0 .. 2N-1], N reduction steps, one conditional subtraction.

STATUS: verified exact. All three functions return the canonical value for every operand shape that
was tried, including the ones designed to break carries: n just above 2^(32N-1), n = 2^(32N)-1, n just
below 2^(32N), and lazily reduced operands in [n, 2n) (5000 cases each, against GMP).

Three things had to be right, and each was wrong at some point:

1. Carry threading. `madc` consumes the carry produced by the *previous* instruction, so a product's
   two halves must not be followed by another product one word lower: the parity split into P and Q
   keeps every chain's products two positions apart, and the two chains are merged at the end.

2. The chain's carry-out must not be rippled by hand. Two words of `addc` used to be emitted after
   each chain, on the assumption that it cannot overflow twice. After the product phase that assumption
   is false - the accumulator holds a whole product, and a run of 0xFFFFFFFF swallows the carry, which
   is exactly what `R mod n` followed by one doubling produces. The reduction therefore accumulates
   each chain's carry-out in the (now dead) Q registers and folds them in with one 46 word chain. Only
   word i is read during step i and every pending carry sits above i+38.

3. The conditional subtraction needs the carry word P[2N] and the borrow-in of the top word, not the
   borrow-out. Getting either wrong is invisible in almost every test: a duplicated top word was off by
   exactly 2^1248 in 0.33% of cases, and dropping P[2N] only shows at full width.

`tools/sos-ptx-replay.py` and the harnesses in gpu/ are what make those distinguishable; a bug in the
generator, in the C++ around it and in the test all look like "the kernel is wrong" without them.
"""
import sys

# The limb count is a parameter. 40 words (1280 bits) is what a Pool Job needs today, and 48 (1536 bits)
# becomes necessary as soon as the Difficulty pushes the Candidate past 1280 bits: the 40 limb core no
# longer applies there and CGBN at 48 limbs measures about twice as slow. W is the accumulator width, as
# the carry chain needs room past 2N-2 and the last reduction step flushes two words above i+N.
N = 40
W = 2*N + 6


def chains(i, js, second):
    """PTX for the products a[i]*operand[j] at position i+j, split into the P and Q carry chains."""
    lines = []
    for arr, parity in (("P", 0), ("Q", 1)):
        chain = [(i + j, j) for j in js if (i + j) % 2 == parity]
        if not chain:
            continue
        for index, (pos, j) in enumerate(chain):
            op = "B%d" % j if second else "A%d" % j
            first = "mad.lo.cc" if index == 0 else "madc.lo.cc"
            lines.append("%s.u32 %s%d, A%d, %s, %s%d;" % (first, arr, pos, i, op, arr, pos))
            lines.append("madc.hi.cc.u32 %s%d, A%d, %s, %s%d;" % (arr, pos + 1, i, op, arr, pos + 1))
        # the chain ends with its carry in flight; ripple it two words further (it cannot overflow
        # twice) and clear the flag, so every row may start its chain with mad.lo.cc
        end = chain[-1][0] + 2
        lines.append("addc.cc.u32 %s%d, %s%d, 0;" % (arr, end, arr, end))
        lines.append("addc.u32 %s%d, %s%d, 0;" % (arr, end + 1, arr, end + 1))
    return lines


def emit_function(kind):
    global N, W
    square = kind == "square"
    second = kind == "multiply"
    lines = ["mov.u32 P%d, 0;" % k for k in range(W)] + ["mov.u32 Q%d, 0;" % k for k in range(W)]
    if square:
        for i in range(N):
            lines += chains(i, range(i + 1, N), second)      # strict upper triangle
    elif second:
        for i in range(N):
            lines += chains(i, range(N), second)
    # merge Q into P in place: one 82 word carry chain, and P is the whole product
    lines.append("add.cc.u32 P0, P0, Q0;")
    lines += ["addc.cc.u32 P%d, P%d, Q%d;" % (k, k, k) for k in range(1, W - 1)]
    lines.append("addc.u32 P%d, P%d, Q%d;" % (W - 1, W - 1, W - 1))
    if square:
        # 2U: shf.l.wrap d, a, b, c is d = (b << c) | (a >> (32 - c)), so the cross-word bit must be
        # P[k-1] (a), never P[k+1]. Descending k keeps P[k-1] unshifted when it is read.
        lines += ["shf.l.wrap.b32 P%d, P%d, P%d, 1;" % (k, k - 1, k) for k in range(W - 1, 0, -1)]
        lines.append("shl.b32 P0, P0, 1;")
        # plus the diagonal a[i]^2 at position 2i, one carry chain over every second word
        for i in range(N):
            k = 2*i
            lines.append("mul.lo.u32 V0, A%d, A%d;" % (i, i))
            lines.append("mul.hi.u32 V1, A%d, A%d;" % (i, i))
            lines.append(("add.cc.u32 P%d, P%d, V0;" if i == 0 else "addc.cc.u32 P%d, P%d, V0;") % (k, k))
            lines.append("addc.cc.u32 P%d, P%d, V1;" % (k + 1, k + 1))
        lines.append("addc.u32 P%d, P%d, 0;" % (2*N, 2*N))
    elif not second:
        lines += ["mov.u32 P%d, A%d;" % (i, i) for i in range(N)]
    # Montgomery reduction: m_i = acc[i] * np0, then add m_i * n, which zeroes acc[i].
    # 2N+1 words per step, the carry threading through consecutive words: word i+j takes the high
    # half of product j-1 and then the low half of product j, so the flag never has to be stored.
    #
    # Each chain's carry-out is NOT rippled here. Rippling two words only works while the words above
    # the chain can absorb it, and after the product phase they cannot: the accumulator is a full
    # product, so a run of 0xffffffff (which happens as soon as an operand is near 2n, exactly what
    # R mod n followed by a doubling produces) swallows the carry and the result silently drifts
    # (found as one rejected prime in the live pipeline, reduction step 24, words 67..77 left at
    # 0xffffffff). The carry is instead accumulated in the carry-save register set Q, at most two
    # carries per position, and folded into P by one 46 word chain before the final subtraction.
    # Only word i is ever read during the reduction and every pending carry sits above i+38, so
    # deferring them cannot affect m_i.
    lines += ["mov.u32 Q%d, 0;" % k for k in range(N, W)]
    for i in range(N):
        lines.append("mul.lo.u32 M, P%d, NP0;" % i)
        # two sequential chains per step, even j then odd j, so that within a chain the products sit
        # two words apart and the carry flag is never consumed at the word it was produced on
        for parity in (0, 1):
            chain = [j for j in range(N) if j % 2 == parity]
            for index, j in enumerate(chain):
                pos = i + j
                first = "mad.lo.cc" if index == 0 else "madc.lo.cc"
                lines.append("%s.u32 P%d, M, N%d, P%d;" % (first, pos, j, pos))
                lines.append("madc.hi.cc.u32 P%d, M, N%d, P%d;" % (pos + 1, j, pos + 1))
            end = i + chain[-1] + 2
            lines.append("addc.cc.u32 Q%d, Q%d, 0;" % (end, end))
    # fold the deferred carries in, then the accumulator is the exact (T + m*n)
    lines.append("add.cc.u32 P%d, P%d, Q%d;" % (N, N, N))
    lines += ["addc.cc.u32 P%d, P%d, Q%d;" % (k, k, k) for k in range(N + 1, W - 1)]
    lines.append("addc.u32 P%d, P%d, Q%d;" % (W - 1, W - 1, W - 1))
    # Bring the top half below n. Branchless: a bra inside inline asm leaves the carry chain and the
    # label scope in ptxas' hands. Subtract into Q (free after the merge) and select.
    # The reducer's output is below 2n, so the comparison has to include the carry word P[2N]: at full
    # width (n >= 2^(32N-1)) the value can reach 2^32N, and dropping that word would compare only the
    # low half and leave a result above n, which the next squaring is not bounded for. One round is
    # enough because the value is below 2n, so a single subtraction lands below n. P[2N] itself is
    # dead after this point (every function zeroes the accumulators on entry), so only the borrow
    # chain needs it.
    lines.append("sub.cc.u32 C, P%d, N0;" % N)
    lines += ["subc.cc.u32 C, P%d, N%d;" % (N + i, i) for i in range(1, N)]
    lines.append("subc.u32 C, P%d, 0;" % (2*N))
    lines.append("setp.eq.u32 PS, C, 0;")
    # the loop's last instruction is already the top word of the difference; its borrow-out is the
    # "P < n" flag and must be discarded, not fed back in as a borrow
    lines.append("sub.cc.u32 Q0, P%d, N0;" % N)
    lines += ["subc.cc.u32 Q%d, P%d, N%d;" % (i, N + i, i) for i in range(1, N - 1)]
    lines.append("subc.u32 Q%d, P%d, N%d;" % (N - 1, 2*N - 1, N - 1))
    lines += ["selp.b32 P%d, Q%d, P%d, PS;" % (N + i, i, N + i) for i in range(N)]
    lines += ["mov.u32 %%%d, P%d;" % (i, N + i) for i in range(N)]

    body = "\\n\\t".join(lines)
    decl = ["const uint32_t a%d = a[%d];" % (i, i) for i in range(N)]
    if second:
        decl += ["const uint32_t b%d = b[%d];" % (i, i) for i in range(N)]
    decl += ["const uint32_t n%d = n[%d];" % (i, i) for i in range(N)]
    decl += ["uint32_t o%d = 0;" % i for i in range(N)]

    index = N
    prelude = []
    for i in range(N):
        prelude.append("mov.u32 A%d, %%%d;" % (i, index)); index += 1
    if second:
        for i in range(N):
            prelude.append("mov.u32 B%d, %%%d;" % (i, index)); index += 1
    for i in range(N):
        prelude.append("mov.u32 N%d, %%%d;" % (i, index)); index += 1
    prelude.append("mov.u32 NP0, %%%d;" % index)
    body = "\\n\\t".join(prelude) + "\\n\\t" + body

    operands = ["a%d" % i for i in range(N)]
    if second:
        operands += ["b%d" % i for i in range(N)]
    operands += ["n%d" % i for i in range(N)] + ["np0"]
    outputs = ", ".join('"=r"(o%d)' % i for i in range(N))
    inputs = ", ".join('"r"(%s)' % name for name in operands)
    stores = "\n\t".join("out[%d] = o%d;" % (i, i) for i in range(N))

    name = {"square": "sos%d_square" % N, "multiply": "sos%d_mul" % N, "normal": "sos%d_normal" % N}[kind]
    params = "const uint32_t a[N%d], const uint32_t b[N%d], const uint32_t n[N%d], uint32_t np0" % (N, N, N) \
        if second else "const uint32_t a[N%d], const uint32_t n[N%d], uint32_t np0" % (N, N)
    comment = {"square": "triangular squaring (%d products + one shift)" % (N*(N+1)//2),
        "multiply": "full product (%d products)" % (N*N),
        "normal": "leaves the Montgomery domain (a / R mod n)"}[kind]
    return """
// %s: %s, SOS Montgomery, canonical result
__device__ __forceinline__ void %s(uint32_t out[N%d], %s) {
	%s
	asm volatile(
		"{\\n\\t"
		".reg .u32 A<%d>, B<%d>, N<%d>, NP0, P<%d>, Q<%d>, C, M, V0, V1;\\n\\t"
		".reg .pred PS;\\n\\t"
		"%s\\n\\t"
		"}"
		: %s
		: %s);
	%s
}
""" % (name, comment, name, N, params, "\n\t".join(decl), N, N, N, W, W, body, outputs, inputs, stores)


def emit_shift():
    global N
    """x <<= shift, branchless and in place: shf.l.wrap.b32 returns b when the count is 0, so the
    same chain shifts by 0 and by 31 without a branch. The exponent digit of a binary ladder is 0
    half the time, so a branch here diverges in every warp."""
    lines = []
    for k in range(N - 1, 0, -1):
        lines.append("shf.l.wrap.b32 %%%d, %%%d, %%%d, %%%d;" % (k, k - 1, k, N))
    lines.append("shl.b32 %%0, %%0, %%%d;" % N)
    body = "\\n\\t".join(lines)
    decl = "\n\t".join("uint32_t x%d = x[%d];" % (i, i) for i in range(N))
    stores = "\n\t".join("x[%d] = x%d;" % (i, i) for i in range(N))
    outputs = ", ".join('"+r"(x%d)' % i for i in range(N))
    return """
// sos%d_shift: x <<= shift (0..31), no reduction, branchless
__device__ __forceinline__ void sos%d_shift(uint32_t x[N%d], uint32_t shift) {
	%s
	asm volatile(
		"{\\n\\t"
		"%s\\n\\t"
		"}"
		: %s
		: "r"(shift));
	%s
}
""" % (N, N, N, decl, body, outputs, stores)


def make_header():
    return """// Generated by tools/gen-sos.py, do not edit by hand.
// SOS Montgomery arithmetic for the Riecoin test: %d words of 32 bits, one thread per Candidate.
#pragma once
#include <cstdint>

#define N%d %d

""" % (N, N, N) + emit_function("square") + emit_function("multiply") + emit_function("normal") + emit_shift()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "gpu/sos40_generated.cuh"
    if len(sys.argv) > 2:
        N = int(sys.argv[2])
        W = 2*N + 6
    header = make_header()
    with open(path, "w") as handle:
        handle.write(header)
    print("wrote %s (%d lines, %d instructions)" % (path, header.count("\n"), header.count(";")))
