"""Minimal fake `streamlit` module to smoke-test app/app.py without a browser.

Every widget returns a sensible default; `scripted` lets a test choose values
(e.g. chat input text or an uploaded file). Unknown calls are recorded no-ops.
"""
from __future__ import annotations

import types


class _State(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


class _Ctx:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class _StopApp(Exception):
    pass


class _Cache:
    def __call__(self, *dargs, **dkw):
        if dargs and callable(dargs[0]) and not dkw:
            return self._wrap(dargs[0])
        return self._wrap

    def _wrap(self, fn):
        cache = {}

        def inner(*a, **k):
            key = (a, tuple(sorted(k.items())))
            if key not in cache:
                cache[key] = fn(*a, **k)
            return cache[key]
        inner.clear = cache.clear
        return inner


def make_stub(scripted: dict | None = None):
    scripted = scripted or {}
    st = types.ModuleType("streamlit")
    st.session_state = _State()
    st.query_params = {}
    st.calls = []
    st.rendered = set()
    st.cache_resource = _Cache()
    st.cache_data = _Cache()
    st.StopApp = _StopApp

    def rec(name):
        def f(*a, **k):
            st.calls.append((name, a, k))
            return None
        return f

    for n in ["set_page_config", "title", "header", "subheader", "write", "markdown", "caption", "info",
              "warning", "success", "error", "dataframe", "image", "metric", "bar_chart", "json", "divider",
              "toast", "code", "table", "line_chart", "area_chart"]:
        setattr(st, n, rec(n))

    def selectbox(label, options, index=0, key=None, format_func=str, **k):
        options = list(options)
        if key and key in scripted:
            st.session_state[key] = scripted[key]
        if key and key in st.session_state and st.session_state[key] in options:
            val = st.session_state[key]
        else:
            val = options[index] if options else None
        if key:
            st.session_state[key] = val
        st.calls.append(("selectbox", label, val))
        format_func(val)
        return val

    def multiselect(label, options, default=None, key=None, format_func=str, **k):
        val = scripted.get(key, st.session_state.get(key, default if default is not None else []))
        if key:
            st.session_state[key] = list(val)
        for v in val:
            format_func(v)
        return list(val)

    st.selectbox = selectbox
    st.multiselect = multiselect
    st.checkbox = lambda label, value=False, **k: value
    st.number_input = lambda label, min_value=None, max_value=None, value=None, **k: value
    st.slider = lambda label, min_value=None, max_value=None, value=None, step=None, **k: value
    def button(label, key=None, on_click=None, args=(), kwargs=None, **k):
        pressed = scripted.get(("button", key or label), False)
        st.calls.append(("button", label, key))
        if pressed and on_click:
            on_click(*args, **(kwargs or {}))
        return pressed

    def radio(label, options, index=0, key=None, **k):
        options = list(options)
        if key and key in scripted:
            st.session_state[key] = scripted[key]
        val = st.session_state.get(key, options[index]) if key else options[index]
        if key:
            st.session_state[key] = val
        st.calls.append(("radio", label, val))
        return val

    def toggle(label, value=False, key=None, **k):
        if key and key in scripted:
            st.session_state[key] = scripted[key]
        v = st.session_state.get(key, value) if key else value
        if key:
            st.session_state[key] = v
        return v

    def select_slider(label, options=(), value=None, key=None, format_func=str, **k):
        options = list(options)
        v = scripted.get(key, st.session_state.get(key, value if value is not None else options[0]))
        if key:
            st.session_state[key] = v
        format_func(v)
        return v

    def text_input(label, value="", key=None, **k):
        v = scripted.get(key, st.session_state.get(key, value)) if key else value
        if key:
            st.session_state[key] = v
        return v
    st.text_input = text_input
    st.toggle = toggle
    st.select_slider = select_slider
    st.button = button
    st.radio = radio
    st.pills = lambda label, options, key=None, on_change=None, **k: radio(label, options, key=key)
    st.column_config = types.SimpleNamespace(DateColumn=lambda *a, **k: None, NumberColumn=lambda *a, **k: None,
                                             TextColumn=lambda *a, **k: None)
    st.download_button = lambda label, data=None, **k: (st.calls.append(("download_button", label, len(str(data)))), False)[1]
    st.container = lambda *a, **k: _Ctx(st)
    st.file_uploader = lambda label, **k: scripted.get("upload")
    st.chat_input = lambda placeholder="", **k: scripted.get("chat")
    st.spinner = lambda *a, **k: _Ctx(st)
    st.expander = lambda *a, **k: _Ctx(st)
    st.chat_message = lambda *a, **k: _Ctx(st)
    st.sidebar = _Ctx(st)
    st.tabs = lambda names: [_Ctx(st) for _ in names]
    st.columns = lambda spec, **k: [_Ctx(st) for _ in range(spec if isinstance(spec, int) else len(spec))]

    def stop():
        raise _StopApp()
    st.stop = stop
    st.rerun = stop
    return st
