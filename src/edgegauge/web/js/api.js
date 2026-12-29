import { useCallback, useEffect, useRef, useState } from "../vendor/htm-preact.js";

const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(code, message, details = {}) {
    super(message);
    this.code = code;
    this.details = details;
  }
}

export async function request(method, path, body) {
  const options = { method };
  if (body instanceof FormData) {
    options.body = body;
  } else if (body) {
    options.body = JSON.stringify(body);
    options.headers = { "content-type": "application/json" };
  }
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch {
    throw new ApiError("offline", "The EdgeGauge server does not answer. Check that it is running.");
  }
  if (response.status === 204) return null;
  const content = await response.json().catch(() => null);
  if (!response.ok) {
    const problem = content?.error;
    throw new ApiError(
      problem?.code ?? "unknown",
      problem?.message ?? `The server answered with status ${response.status}.`,
      problem?.details,
    );
  }
  return content;
}

/**
 * Load a path and keep the last good data while reloading.
 * `interval(data)` returns the milliseconds until the next reload, or nothing to stop.
 */
export function useResource(path, interval) {
  const [state, setState] = useState({ data: null, error: null });
  const timer = useRef(null);
  const latest = useRef(path);
  latest.current = path;

  const load = useCallback(async () => {
    clearTimeout(timer.current);
    if (!path) return;
    try {
      const data = await request("GET", path);
      if (latest.current !== path) return;
      setState({ data, error: null });
      const wait = interval?.(data);
      if (wait) timer.current = setTimeout(load, wait);
    } catch (error) {
      if (latest.current !== path) return;
      setState((old) => ({ data: old.data, error }));
      // These pass by themselves: a short outage while watching a run, and a benchmark of
      // another program that keeps the server from looking for backends.
      if ((interval && error.code === "offline") || error.code === "benchmark_running")
        timer.current = setTimeout(load, 3000);
    }
  }, [path]);

  useEffect(() => {
    setState({ data: null, error: null });
    load();
    return () => clearTimeout(timer.current);
  }, [load]);

  return { ...state, reload: load };
}

/** Run an action once at a time and keep its error for display. */
export function useAction(action) {
  const [state, setState] = useState({ busy: false, error: null });
  const run = async (...args) => {
    setState({ busy: true, error: null });
    try {
      const result = await action(...args);
      setState({ busy: false, error: null });
      return result;
    } catch (error) {
      setState({ busy: false, error });
      return undefined;
    }
  };
  return [run, state];
}
