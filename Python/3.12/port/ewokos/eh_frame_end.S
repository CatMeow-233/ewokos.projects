/*
 * .eh_frame terminator for -nostdlib C++ shared objects.
 *
 * A normal -shared link gets this zero word from crtendS.o, which the
 * compiler driver appends after every other input. EWOK_SO_FLAGS uses
 * -nostdlib (no crt, no host libc: every libc symbol resolves against the
 * host's export tables at load time), so nothing terminates the section.
 *
 * libgcc's last_fde() walks the registered .eh_frame until it reads a zero
 * length word - it has no section size to bound the walk. Without the
 * terminator __register_frame() -> classify_object_over_fdes() runs straight
 * off the end of .eh_frame into .gcc_except_table, reads a bogus length and
 * faults far outside the mapped span on the very first throw.
 *
 * This object must be the LAST input on the link line so its .eh_frame input
 * section lands after all the others.
 */
	.section .eh_frame,"a",@progbits
	.balign 4
	.long 0