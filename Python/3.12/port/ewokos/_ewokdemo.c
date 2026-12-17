/* _ewokdemo - multi-phase-init C extension for the EwokOS dynload test suite.
 *
 * Built as a real ET_DYN .so (EWOK_SO_FLAGS) and installed into
 * /lib/python3.12/lib-dynload, so importing it exercises the full dynamic
 * path: ExtensionFileLoader -> _imp.create_dynamic -> dlopen -> relocation
 * of the undefined Py* references against the host export table ->
 * PyModule_FromDefAndSpec (multi-phase).
 *
 * The functions deliberately span the C API surfaces a real extension uses:
 * argument parsing, long/unicode/list/bytes construction, sequence protocol,
 * error raising, and capsules (host pointers crossing the boundary).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *
demo_add(PyObject *self, PyObject *args)
{
    int a, b;
    if (!PyArg_ParseTuple(args, "ii", &a, &b)) {
        return NULL;
    }
    return PyLong_FromLong(a + b);
}

static PyObject *
demo_fib(PyObject *self, PyObject *args)
{
    int n;
    if (!PyArg_ParseTuple(args, "i", &n)) {
        return NULL;
    }
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 0");
        return NULL;
    }
    long a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        long t = a + b;
        a = b;
        b = t;
    }
    return PyLong_FromLong(a);
}

static PyObject *
demo_greet(PyObject *self, PyObject *args)
{
    const char *name;
    if (!PyArg_ParseTuple(args, "s", &name)) {
        return NULL;
    }
    return PyUnicode_FromFormat("hello, %s, from EwokOS", name);
}

static PyObject *
demo_sumseq(PyObject *self, PyObject *args)
{
    PyObject *seq;
    if (!PyArg_ParseTuple(args, "O", &seq)) {
        return NULL;
    }
    PyObject *fast = PySequence_Fast(seq, "expected a sequence");
    if (fast == NULL) {
        return NULL;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    long long total = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PySequence_Fast_GET_ITEM(fast, i);
        long long v = PyLong_AsLongLong(item);
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(fast);
            return NULL;
        }
        total += v;
    }
    Py_DECREF(fast);
    return PyLong_FromLongLong(total);
}

static PyObject *
demo_fail(PyObject *self, PyObject *args)
{
    const char *kind;
    if (!PyArg_ParseTuple(args, "s", &kind)) {
        return NULL;
    }
    if (strcmp(kind, "value") == 0) {
        PyErr_SetString(PyExc_ValueError, "demo value error");
    }
    else if (strcmp(kind, "type") == 0) {
        PyErr_SetString(PyExc_TypeError, "demo type error");
    }
    else if (strcmp(kind, "runtime") == 0) {
        PyErr_SetString(PyExc_RuntimeError, "demo runtime error");
    }
    else {
        PyErr_Format(PyExc_LookupError, "unknown failure kind: %s", kind);
    }
    return NULL;
}

/* Capsule round trip: a host-side pointer handed to Python and read back. */
static int demo_secret = 20261211;

static PyObject *
demo_capsule_new(PyObject *self, PyObject *noargs)
{
    return PyCapsule_New(&demo_secret, "_ewokdemo.secret", NULL);
}

static PyObject *
demo_capsule_get(PyObject *self, PyObject *args)
{
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) {
        return NULL;
    }
    int *p = (int *)PyCapsule_GetPointer(cap, "_ewokdemo.secret");
    if (p == NULL) {
        return NULL;
    }
    return PyLong_FromLong(*p);
}

static PyObject *
demo_bytes_xor(PyObject *self, PyObject *args)
{
    Py_buffer buf;
    int key;
    if (!PyArg_ParseTuple(args, "y*i", &buf, &key)) {
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, buf.len);
    if (out != NULL) {
        const unsigned char *src = (const unsigned char *)buf.buf;
        char *dst = PyBytes_AS_STRING(out);
        for (Py_ssize_t i = 0; i < buf.len; i++) {
            dst[i] = (char)(src[i] ^ (unsigned char)key);
        }
    }
    PyBuffer_Release(&buf);
    return out;
}

static PyMethodDef demo_methods[] = {
    {"add", demo_add, METH_VARARGS, "add two ints"},
    {"fib", demo_fib, METH_VARARGS, "n-th Fibonacci number"},
    {"greet", demo_greet, METH_VARARGS, "format a greeting"},
    {"sumseq", demo_sumseq, METH_VARARGS, "sum a sequence of ints"},
    {"fail", demo_fail, METH_VARARGS, "raise the named exception kind"},
    {"capsule_new", demo_capsule_new, METH_NOARGS, "wrap a host pointer"},
    {"capsule_get", demo_capsule_get, METH_VARARGS, "read the wrapped pointer"},
    {"bytes_xor", demo_bytes_xor, METH_VARARGS, "xor a bytes-like object"},
    {NULL, NULL, 0, NULL}
};

static int
demo_exec(PyObject *m)
{
    if (PyModule_AddFunctions(m, demo_methods) < 0) {
        return -1;
    }
    if (PyModule_AddIntConstant(m, "ANSWER", 42) < 0) {
        return -1;
    }
    if (PyModule_AddStringConstant(m, "TAG", "ewokos") < 0) {
        return -1;
    }
    return 0;
}

static PyModuleDef_Slot demo_slots[] = {
    {Py_mod_exec, demo_exec},
    {0, NULL}
};

static struct PyModuleDef demo_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_ewokdemo",
    .m_doc = "EwokOS dynamic-loading demo extension (multi-phase init)",
    .m_size = 0,
    .m_slots = demo_slots,
};

PyMODINIT_FUNC
PyInit__ewokdemo(void)
{
    return PyModuleDef_Init(&demo_module);
}