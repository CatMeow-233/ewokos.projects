/*
 * .eh_frame start anchor for the -nostdlib interpreter link.
 *
 * The host executable carries the shared C++ runtime (__cxa_throw,
 * __gxx_personality_v0, _Unwind_* from --whole-archive -lsupc++ and libgcc),
 * and those functions have their own FDEs in the host's .eh_frame.  libgcc
 * only searches tables that were handed to __register_frame(), so the host
 * must register its own section at startup or the very first unwind step -
 * the frame of __cxa_throw itself - finds no FDE, _Unwind_RaiseException()
 * returns _URC_END_OF_STACK and libstdc++ calls std::terminate().
 *
 * A normal link gets the section bounds from crtbeginS.o/crtendS.o
 * (__EH_FRAME_BEGIN__ and the terminating zero word).  -nostdlib drops both,
 * so this object supplies the start symbol and eh_frame_end.S supplies the
 * terminator.
 *
 * This object must be the FIRST input on the link line: ld concatenates the
 * .eh_frame input sections in link order, so a zero-length contribution at
 * the head places the symbol exactly at the merged section's first byte.
 * It emits no data - only the symbol.
 */
        .section .eh_frame,"a",@progbits
        .balign 4
        .globl __ewok_eh_frame_begin
__ewok_eh_frame_begin: