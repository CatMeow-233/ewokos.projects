/*
 * _ewokcpp - C++ dynamic-loading demo extension for the EwokOS python port.
 *
 * Built through the project-local toolchain exemption (see the Makefile's
 * CXX_EXT_CFLAGS): real libstdc++ headers, -fexceptions -frtti, while the
 * rest of the tree keeps -fno-exceptions -fno-rtti -nostdinc++.
 *
 * Runtime sharing: this .so links ONLY -lstdc++. Every __cxa_ / _Unwind_ /
 * operator-new / typeinfo-machinery reference stays undefined at link time
 * and resolves against the interpreter's published C++ ABI table, so there
 * is ONE unwinder and ONE set of base type_info across the dlopen boundary.
 * libdl registers this object's .eh_frame (PT_GNU_EH_FRAME) before the
 * constructors run, which is what lets exceptions unwind through this code.
 *
 * thread_local compiles to emulated TLS (__emutls_get_address, no PT_TLS):
 * the host's libewoksys provides the multi-task version, so each pthread
 * gets its own storage - tls_thread_probe() proves it from inside C++.
 *
 * No global object with a non-trivial destructor: nothing registers an
 * atexit/__cxa_atexit callback pointing into this .so, so dlclose cannot
 * leave a dangling destructor behind. The Track array below uses explicit
 * construction/destruction for the same reason.
 */

#include <Python.h>

#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <typeinfo>
#include <new>

/* The crt is not linked (-nostdlib); provide the DSO handle ourselves.
 * Defined inside extern "C" rather than declared extern + initialized, which
 * cc1plus warns about. */
extern "C" {
void* __dso_handle = nullptr;
}

/* ------------------------------------------------------------------ */
/* EwokOS pthread ABI, declared by hand                                */
/* ------------------------------------------------------------------ */
/* This TU compiles against the toolchain's newlib headers (libstdc++
 * internals expect them), whose pthread.h is not EwokOS's. The kernel-task
 * pthread layer uses scalar handles; declare exactly that ABI instead of
 * including either header. Layout source: libewoksys/include/pthread.h. */
extern "C" {
typedef int32_t ewok_pthread_t;
typedef int32_t ewok_pthread_mutex_t;
int  ewok_pthread_create(ewok_pthread_t*, const void*, void* (*)(void*), void*)
	__asm__("pthread_create");
int  ewok_pthread_join(ewok_pthread_t, void**) __asm__("pthread_join");
int  ewok_pthread_mutex_init(ewok_pthread_mutex_t*, const void*)
	__asm__("pthread_mutex_init");
int  ewok_pthread_mutex_lock(ewok_pthread_mutex_t*) __asm__("pthread_mutex_lock");
int  ewok_pthread_mutex_unlock(ewok_pthread_mutex_t*) __asm__("pthread_mutex_unlock");
int  ewok_pthread_mutex_destroy(ewok_pthread_mutex_t*) __asm__("pthread_mutex_destroy");
}

/* ------------------------------------------------------------------ */
/* exceptions                                                          */
/* ------------------------------------------------------------------ */

namespace {

struct CustomError : std::exception {
	const char* what() const noexcept override { return "custom C++ failure"; }
};

/* Thrown from a frame below std::vector/std::string activity so the test
 * can assert the unwind crossed STL frames. */
void deep_throw(int n) {
	std::vector<int> v;
	for(int i = 0; i < n; i++)
		v.push_back(i * i);
	std::string tag = "deep";
	if(v.size() == static_cast<size_t>(n) && !tag.empty())
		throw std::runtime_error("thrown through STL frames");
}

PyObject* throw_std(PyObject*, PyObject* args) {
	int kind = 0;
	if(!PyArg_ParseTuple(args, "i", &kind))
		return nullptr;
	try {
		switch(kind) {
		case 0: throw std::runtime_error("runtime failure");
		case 1: throw std::logic_error("logic failure");
		case 2: throw CustomError();
		default:
			PyErr_SetString(PyExc_ValueError, "kind must be 0, 1 or 2");
			return nullptr;
		}
	} catch(const std::exception& e) {
		/* caught inside C++; mapped to the Python error surface */
		PyErr_SetString(PyExc_RuntimeError, e.what());
		return nullptr;
	}
}

PyObject* throw_through_stl(PyObject*, PyObject*) {
	try {
		deep_throw(8);
	} catch(const std::runtime_error& e) {
		return Py_BuildValue("s", e.what());
	}
	PyErr_SetString(PyExc_RuntimeError, "deep_throw did not throw");
	return nullptr;
}

/* Destructor-counting unwind probe. Track objects live in raw storage and
 * are constructed/destroyed explicitly: a static-duration array of them
 * would register global destructors pointing into this .so. */
struct Track {
	static int alive;
	int id;
	explicit Track(int i) : id(i) { alive++; }
	~Track() { alive--; }
};
int Track::alive = 0;
int track_peak = 0;   /* alive count captured at the throw point */

void make_tracks_throw(int n) {
	std::vector<Track> v;
	v.reserve(static_cast<size_t>(n));
	for(int i = 0; i < n; i++)
		v.emplace_back(i);
	track_peak = Track::alive;
	throw std::runtime_error("unwind count");   /* v's elements must die */
}

PyObject* unwind_dtors(PyObject*, PyObject* args) {
	int n = 4;
	if(!PyArg_ParseTuple(args, "|i", &n))
		return nullptr;
	if(n < 1 || n > 1024) {
		PyErr_SetString(PyExc_ValueError, "n out of range");
		return nullptr;
	}
	int before = Track::alive;
	track_peak = before;
	try {
		make_tracks_throw(n);
	} catch(const std::runtime_error&) {
		/* every Track constructed before the throw must be destroyed, and
		 * nothing may be left over: peak minus the post-unwind count is the
		 * number of destructors the unwind actually ran. */
		int destroyed = track_peak - Track::alive;
		if(Track::alive != before) {
			PyErr_SetString(PyExc_RuntimeError, "Track objects leaked");
			return nullptr;
		}
		return PyLong_FromLong(destroyed);
	}
	PyErr_SetString(PyExc_RuntimeError, "make_tracks_throw did not throw");
	return nullptr;
}

/* ------------------------------------------------------------------ */
/* RTTI                                                                */
/* ------------------------------------------------------------------ */

struct Base { virtual ~Base() = default; };
struct Derived : Base {};
struct Other : Base {};

PyObject* rtti_name(PyObject*, PyObject* args) {
	int which = 0;
	if(!PyArg_ParseTuple(args, "i", &which))
		return nullptr;
	Base* obj;
	switch(which) {
	case 0: obj = new Derived(); break;
	case 1: obj = new Other(); break;
	default:
		PyErr_SetString(PyExc_ValueError, "which must be 0 or 1");
		return nullptr;
	}
	std::string name = typeid(*obj).name();   /* dynamic type, not Base */
	delete obj;
	return PyUnicode_FromString(name.c_str());
}

PyObject* downcast_ok(PyObject*, PyObject* args) {
	int which = 0;
	if(!PyArg_ParseTuple(args, "i", &which))
		return nullptr;
	Base* obj = (which == 0) ? static_cast<Base*>(new Derived())
	                         : static_cast<Base*>(new Other());
	Derived* d = dynamic_cast<Derived*>(obj);
	delete obj;
	return PyBool_FromLong(d != nullptr);
}

/* ------------------------------------------------------------------ */
/* STL round trip                                                      */
/* ------------------------------------------------------------------ */

PyObject* stl_roundtrip(PyObject*, PyObject* args) {
	PyObject* seq;
	if(!PyArg_ParseTuple(args, "O", &seq))
		return nullptr;
	PyObject* fast = PySequence_Fast(seq, "expected a sequence");
	if(fast == nullptr)
		return nullptr;
	std::vector<long> v;
	Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
	for(Py_ssize_t i = 0; i < n; i++) {
		long x = PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, i));
		if(x == -1 && PyErr_Occurred()) {
			Py_DECREF(fast);
			return nullptr;
		}
		v.push_back(x);
	}
	Py_DECREF(fast);
	std::sort(v.begin(), v.end());
	std::map<long, long> squares;
	std::string joined;
	for(long x : v) {
		squares[x] = x * x;
		if(!joined.empty())
			joined += ",";
		joined += std::to_string(x);
	}
	PyObject* sorted = PyList_New(static_cast<Py_ssize_t>(v.size()));
	if(sorted == nullptr)
		return nullptr;
	for(size_t i = 0; i < v.size(); i++)
		PyList_SET_ITEM(sorted, static_cast<Py_ssize_t>(i), PyLong_FromLong(v[i]));
	/* "N" steals the list reference PyList_New handed us */
	return Py_BuildValue("NsN", sorted, joined.c_str(),
	                     PyLong_FromLong(static_cast<long>(squares.size())));
}

/* ------------------------------------------------------------------ */
/* thread_local (emulated TLS, per-task storage in the host)           */
/* ------------------------------------------------------------------ */

namespace {
thread_local int tls_value = -1;
}

PyObject* tls_set(PyObject*, PyObject* args) {
	int v;
	if(!PyArg_ParseTuple(args, "i", &v))
		return nullptr;
	tls_value = v;
	Py_RETURN_NONE;
}

PyObject* tls_get(PyObject*, PyObject*) {
	return PyLong_FromLong(tls_value);
}

struct TlsProbeArg { int id; int result; };

void* tls_probe_worker(void* p) {
	TlsProbeArg* a = static_cast<TlsProbeArg*>(p);
	tls_value = a->id * 100 + 7;
	/* yield-ish churn so interleaving is real, then read OUR slot back */
	for(int i = 0; i < 1000; i++)
		tls_value += 0;
	a->result = tls_value;
	return nullptr;
}

PyObject* tls_thread_probe(PyObject*, PyObject* args) {
	int n = 4;
	if(!PyArg_ParseTuple(args, "|i", &n))
		return nullptr;
	if(n < 1 || n > 16) {
		PyErr_SetString(PyExc_ValueError, "n out of range");
		return nullptr;
	}
	tls_value = 424242;                 /* main-thread sentinel */
	std::vector<ewok_pthread_t> tids(static_cast<size_t>(n));
	std::vector<TlsProbeArg> argvec(static_cast<size_t>(n));
	for(int i = 0; i < n; i++) {
		argvec[static_cast<size_t>(i)].id = i + 1;
		argvec[static_cast<size_t>(i)].result = -1;
		if(ewok_pthread_create(&tids[static_cast<size_t>(i)], nullptr,
		                       tls_probe_worker, &argvec[static_cast<size_t>(i)]) != 0) {
			PyErr_SetString(PyExc_RuntimeError, "pthread_create failed");
			return nullptr;
		}
	}
	for(int i = 0; i < n; i++)
		ewok_pthread_join(tids[static_cast<size_t>(i)], nullptr);
	PyObject* out = PyList_New(n);
	if(out == nullptr)
		return nullptr;
	for(int i = 0; i < n; i++)
		PyList_SET_ITEM(out, i, PyLong_FromLong(argvec[static_cast<size_t>(i)].result));
	/* the main thread's slot must be untouched by the workers */
	if(tls_value != 424242) {
		Py_DECREF(out);
		PyErr_SetString(PyExc_RuntimeError, "main-thread TLS was clobbered");
		return nullptr;
	}
	return out;
}

/* ------------------------------------------------------------------ */
/* mutex-protected counter                                             */
/* ------------------------------------------------------------------ */

namespace {
ewok_pthread_mutex_t race_lock;
long race_counter;
int race_iters;
}

void* race_worker(void*) {
	for(int i = 0; i < race_iters; i++) {
		ewok_pthread_mutex_lock(&race_lock);
		race_counter++;
		ewok_pthread_mutex_unlock(&race_lock);
	}
	return nullptr;
}

PyObject* race_count(PyObject*, PyObject* args) {
	int nthreads = 4, iters = 1000;
	if(!PyArg_ParseTuple(args, "|ii", &nthreads, &iters))
		return nullptr;
	if(nthreads < 1 || nthreads > 16 || iters < 1 || iters > 100000) {
		PyErr_SetString(PyExc_ValueError, "arguments out of range");
		return nullptr;
	}
	race_counter = 0;
	race_iters = iters;
	if(ewok_pthread_mutex_init(&race_lock, nullptr) != 0) {
		PyErr_SetString(PyExc_RuntimeError, "pthread_mutex_init failed");
		return nullptr;
	}
	std::vector<ewok_pthread_t> tids(static_cast<size_t>(nthreads));
	for(int i = 0; i < nthreads; i++) {
		if(ewok_pthread_create(&tids[static_cast<size_t>(i)], nullptr,
		                       race_worker, nullptr) != 0) {
			PyErr_SetString(PyExc_RuntimeError, "pthread_create failed");
			ewok_pthread_mutex_destroy(&race_lock);
			return nullptr;
		}
	}
	for(int i = 0; i < nthreads; i++)
		ewok_pthread_join(tids[static_cast<size_t>(i)], nullptr);
	ewok_pthread_mutex_destroy(&race_lock);
	return PyLong_FromLong(race_counter);
}

}   /* anonymous namespace */

/* ------------------------------------------------------------------ */
/* module definition (multi-phase init, public C API only)             */
/* ------------------------------------------------------------------ */

static PyMethodDef ewokcpp_methods[] = {
	{"throw_std", throw_std, METH_VARARGS,
	 "Throw a C++ exception (0=runtime_error 1=logic_error 2=custom), catch it "
	 "in C++ and raise RuntimeError with its what()."},
	{"throw_through_stl", throw_through_stl, METH_NOARGS,
	 "Throw through std::vector/std::string frames and return what()."},
	{"unwind_dtors", unwind_dtors, METH_VARARGS,
	 "Return how many Track destructors ran while unwinding a throw (== n)."},
	{"rtti_name", rtti_name, METH_VARARGS,
	 "typeid(*obj).name() for a heap Base* (0=Derived 1=Other)."},
	{"downcast_ok", downcast_ok, METH_VARARGS,
	 "dynamic_cast<Derived*> success path (0) / failure path (1)."},
	{"stl_roundtrip", stl_roundtrip, METH_VARARGS,
	 "vector+sort+map+string round trip: (sorted_list, joined, map_size)."},
	{"tls_set", tls_set, METH_VARARGS, "Set this thread's thread_local int."},
	{"tls_get", tls_get, METH_NOARGS, "Get this thread's thread_local int."},
	{"tls_thread_probe", tls_thread_probe, METH_VARARGS,
	 "Spawn n pthreads writing/reading their own thread_local; return values."},
	{"race_count", race_count, METH_VARARGS,
	 "n_threads x iters mutex-protected increments; return the counter."},
	{nullptr, nullptr, 0, nullptr}
};

static int ewokcpp_exec(PyObject* m) {
	(void)m;
	return 0;
}

static PyModuleDef_Slot ewokcpp_slots[] = {
	{Py_mod_exec, (void*)ewokcpp_exec},
	{0, nullptr}
};

static struct PyModuleDef ewokcpp_module = {
	PyModuleDef_HEAD_INIT,
	"_ewokcpp",
	"C++ dynamic-loading demo: exceptions, RTTI, STL, thread_local, pthreads.",
	0,
	ewokcpp_methods,
	ewokcpp_slots,
	nullptr,
	nullptr,
	nullptr
};

PyMODINIT_FUNC PyInit__ewokcpp(void) {
	return PyModuleDef_Init(&ewokcpp_module);
}