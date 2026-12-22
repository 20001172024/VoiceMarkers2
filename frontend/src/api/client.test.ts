import { ApiError, predictAudio, wakeServer } from "./client";
import { jsonResponse, prediction } from "../test/fixtures";

afterEach(() => vi.restoreAllMocks());

describe("predictAudio", () => {
  it("posts the raw audio with its content type", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(prediction));
    const audio = new Blob(["RIFF"], { type: "audio/webm;codecs=opus" });

    const result = await predictAudio(audio);

    expect(result.prediction.label).toBe(prediction.prediction.label);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/predict\/audio$/);
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(audio);
    expect((init?.headers as Record<string, string>)["Content-Type"]).toBe(
      "audio/webm;codecs=opus",
    );
  });

  it("surfaces the server's user-facing error message and code", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        { error: { code: "silent", message: "The recording is silent." }, disclaimer: "d" },
        422,
      ),
    );
    await expect(predictAudio(new Blob())).rejects.toMatchObject({
      code: "silent",
      status: 422,
      message: "The recording is silent.",
    });
  });

  it("explains network failures", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    const error = await predictAudio(new Blob(), { retryForMs: 0 }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("network_error");
  });

  it("copes with a non-JSON error body", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("Bad gateway", { status: 502 }));
    await expect(predictAudio(new Blob(), { retryForMs: 0 })).rejects.toMatchObject({
      code: "http_error",
      status: 502,
    });
  });

  it("retries while the host is waking up, then returns the result", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new TypeError("Failed to fetch")) // asleep: no CORS headers
      .mockResolvedValueOnce(new Response("<html>502</html>", { status: 502 }))
      .mockResolvedValueOnce(new Response("<html>503</html>", { status: 503 }))
      .mockResolvedValueOnce(jsonResponse(prediction));

    const result = await predictAudio(new Blob(), { retryDelayMs: 0 });

    expect(result.prediction.label).toBe(prediction.prediction.label);
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("does not retry the app's own errors", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        {
          error: { code: "model_unavailable", message: "The model is not available right now." },
          disclaimer: "d",
        },
        503,
      ),
    );
    await expect(predictAudio(new Blob(), { retryDelayMs: 0 })).rejects.toMatchObject({
      code: "model_unavailable",
      status: 503,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("gives up once the retry window has passed", async () => {
    vi.useFakeTimers();
    try {
      const fetchMock = vi
        .spyOn(globalThis, "fetch")
        .mockImplementation(() => Promise.resolve(new Response("bad gateway", { status: 502 })));
      const outcome = predictAudio(new Blob(), { retryForMs: 10_000, retryDelayMs: 3_000 }).catch(
        (e: unknown) => e,
      );
      await vi.advanceTimersByTimeAsync(20_000);
      const error = await outcome;
      expect(error).toMatchObject({ code: "http_error", status: 502 });
      expect(fetchMock).toHaveBeenCalledTimes(4); // at 0, 3, 6 and 9 s
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("wakeServer", () => {
  it("pings /health and ignores failures", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("offline"));
    expect(() => wakeServer()).not.toThrow();
    await Promise.resolve();
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/health$/);
  });
});
