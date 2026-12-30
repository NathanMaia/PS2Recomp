#ifndef PS2X_SSE41_H
#define PS2X_SSE41_H

// PS2X_HAS_SSE41: the SSE4.1 intrinsics (_mm_blend_ps, _mm_blendv_ps,
// _mm_cvtepu16_epi32 and the like) may be used here.
//
// GCC and Clang define __SSE4_1__ only when the target allows SSE4.1, and the
// default x86-64 target does not. MSVC never defines it, but its intrinsics
// need no target flag, so on x64 they are always usable. clang-cl defines
// _MSC_VER too and needs the flag as clang does, so it is left out. Arm64
// defines neither, and keeps the paths it had.
#if defined(__SSE4_1__) || (defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64))
#define PS2X_HAS_SSE41 1
#endif

#endif
