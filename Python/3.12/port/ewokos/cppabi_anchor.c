/*
 * Anchor for the shared C++ ABI runtime.
 *
 * The interpreter itself is C and never references the C++ runtime, so
 * merely listing -lsupc++ -lgcc on the link line would extract nothing
 * from the archives. This object takes the address of every runtime root
 * a dlopen'd C++ extension may bind to; the references make ld pull the
 * members in (libsupc++ additionally goes through --whole-archive so the
 * entire __cxa_/typeinfo surface is present, not just this closure).
 *
 * Only the libgcc roots need naming here: __register_frame/__deregister_frame
 * are called by libdl's eh_frame pass, and the _Unwind_* entry points back
 * __cxa_throw and __gxx_personality_v0. libgcc's emutls member is deliberately
 * NOT anchored - libewoksys already provides the multi-task version of
 * __emutls_get_address, and anchoring it would drag in the single-threaded
 * duplicate.
 *
 * The symbols are never called; taking addresses is enough for extraction.
 * The asm labels keep this a plain C translation unit.
 */

#include <stdint.h>

#define ANCHOR(name) extern const char anchor_##name[] __asm__(#name)

ANCHOR(__register_frame);
ANCHOR(__deregister_frame);
ANCHOR(_Unwind_RaiseException);
ANCHOR(_Unwind_Resume);
ANCHOR(_Unwind_DeleteException);
ANCHOR(_Unwind_GetLanguageSpecificData);
ANCHOR(_Unwind_GetRegionStart);
ANCHOR(_Unwind_GetIP);
ANCHOR(_Unwind_GetIPInfo);
ANCHOR(_Unwind_GetCFA);
ANCHOR(_Unwind_SetGR);
ANCHOR(_Unwind_SetIP);
ANCHOR(_Unwind_FindEnclosingFunction);
ANCHOR(_Unwind_Backtrace);

const void* const __cppabi_anchor[] = {
	(const void*)anchor___register_frame,
	(const void*)anchor___deregister_frame,
	(const void*)anchor__Unwind_RaiseException,
	(const void*)anchor__Unwind_Resume,
	(const void*)anchor__Unwind_DeleteException,
	(const void*)anchor__Unwind_GetLanguageSpecificData,
	(const void*)anchor__Unwind_GetRegionStart,
	(const void*)anchor__Unwind_GetIP,
	(const void*)anchor__Unwind_GetIPInfo,
	(const void*)anchor__Unwind_GetCFA,
	(const void*)anchor__Unwind_SetGR,
	(const void*)anchor__Unwind_SetIP,
	(const void*)anchor__Unwind_FindEnclosingFunction,
	(const void*)anchor__Unwind_Backtrace,
};