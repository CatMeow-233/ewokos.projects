/* _ewoklegacy - single-phase-init C extension for the EwokOS dynload suite.
 *
 * The companion of _ewokdemo: same .so loading path, but PyModule_Create
 * (m_size = -1) instead of PyModuleDef_Init, so the import machinery takes
 * the legacy single-phase branch (_PyImport_FixupExtensionObject) rather
 * than PyModule_FromDefAndSpec. Two resident .so objects also prove libdl
 * handles more than one loaded extension at a time.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *
legacy_ping(PyObject *self, PyObject *noargs)
{
    return PyUnicode_FromString("pong");
}

static PyObject *
legacy_double(PyObject *self, PyObject *args)
{
    long v;
    if (!PyArg_ParseTuple(args, "l", &v)) {
        return NULL;
    }
    return PyLong_FromLong(v * 2);
}

static PyMethodDef legacy_methods[] = {
    {"ping", legacy_ping, METH_NOARGS, "reply pong"},
    {"double", legacy_double, METH_VARARGS, "double a long"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef legacy_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_ewoklegacy",
    .m_doc = "EwokOS dynamic-loading demo extension (single-phase init)",
    .m_size = -1,
    .m_methods = legacy_methods,
};

PyMODINIT_FUNC
PyInit__ewoklegacy(void)
{
    PyObject *m = PyModule_Create(&legacy_module);
    if (m == NULL) {
        return NULL;
    }
    if (PyModule_AddIntConstant(m, "LEGACY", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}