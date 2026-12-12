/* SPDX-License-Identifier: Apache-2.0
 * Exact typed validation and equality for builtin integer sequences.
 * No token-range, fingerprint, request, tensor or KV semantics live here.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>

static unsigned long long invocation_count = 0;

static PyObject *all_builtin_ints(PyObject *self, PyObject *sequence) {
    (void)self;
    if (invocation_count != ULLONG_MAX) ++invocation_count;
    if (!PyList_CheckExact(sequence) && !PyTuple_CheckExact(sequence)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    /* CPython holds the GIL; no callback, allocation or token conversion can
       mutate sequence while its borrowed item pointers are examined. */
    Py_ssize_t length = PySequence_Fast_GET_SIZE(sequence);
    PyObject **items = PySequence_Fast_ITEMS(sequence);
    for (Py_ssize_t i = 0; i < length; ++i) {
        if (!PyLong_CheckExact(items[i])) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyObject *same_builtin_ints(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "same_builtin_ints requires two arguments");
        return NULL;
    }
    PyObject *incoming = args[0];
    PyObject *saved = args[1];
    if ((!PyList_CheckExact(incoming) && !PyTuple_CheckExact(incoming)) ||
        !PyTuple_CheckExact(saved)) {
        Py_RETURN_FALSE;
    }
    Py_ssize_t length = PySequence_Fast_GET_SIZE(incoming);
    if (length != PyTuple_GET_SIZE(saved)) Py_RETURN_FALSE;

    PyObject **items = PySequence_Fast_ITEMS(incoming);
    for (Py_ssize_t i = 0; i < length; ++i) {
        PyObject *value = items[i];
        PyObject *expected = PyTuple_GET_ITEM(saved, i);
        if (!PyLong_CheckExact(value)) Py_RETURN_FALSE;
        if (value == expected) continue;
        if (!PyLong_CheckExact(expected)) Py_RETURN_FALSE;
        int equal = PyObject_RichCompareBool(value, expected, Py_EQ);
        if (equal < 0) return NULL;
        if (!equal) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyObject *calls(PyObject *self, PyObject *unused) {
    (void)self;
    (void)unused;
    return PyLong_FromUnsignedLongLong(invocation_count);
}

static PyMethodDef methods[] = {
    {"all_builtin_ints", all_builtin_ints, METH_O,
     "Exact builtin-int type predicate, or NotImplemented for other sequences."},
    {"same_builtin_ints", _PyCFunction_CAST(same_builtin_ints), METH_FASTCALL,
     "Exact builtin-int equality against an immutable tuple. Other types never compare equal."},
    {"calls", calls, METH_NOARGS, "Number of actual native predicate invocations."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_cdb_av_prefix_types",
    "Optional CPython typed sequence operations; no model or cache state.",
    -1, methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__cdb_av_prefix_types(void) {
    return PyModule_Create(&module);
}
