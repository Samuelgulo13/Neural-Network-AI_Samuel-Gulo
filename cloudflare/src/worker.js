/**
 * Cloudflare Worker untuk menyajikan Aplikasi Web & Model TFLite Dual-Output
 * Klasifikasi 14 Komponen Komputer + Filter Penolak Objek Asing 3 Lapis.
 */

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    try {
      if (url.pathname === "/api/cloud-health") {
        console.log(
          JSON.stringify({
            message: "health_check",
            method: request.method,
            path: url.pathname,
          })
        );
        return Response.json(
          {
            status: "online",
            platform: "cloudflare-workers",
            inference_mode: "edge-static-litert-wasm",
            model_asset: "/models/pc_parts_model.tflite",
          },
          {
            status: 200,
            headers: {
              "Cache-Control": "no-store",
            },
          }
        );
      }

      const response = await env.ASSETS.fetch(request);
      const headers = new Headers(response.headers);

      if (url.pathname.endsWith(".tflite")) {
        headers.set("Content-Type", "application/octet-stream");
        headers.set("Cache-Control", "public, max-age=86400");
      } else if (url.pathname.endsWith(".wasm")) {
        headers.set("Content-Type", "application/wasm");
        headers.set("Cache-Control", "public, max-age=604800, immutable");
      }

      headers.set("X-Content-Type-Options", "nosniff");

      return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    } catch (err) {
      console.error(
        JSON.stringify({
          message: "worker_fetch_failed",
          path: url.pathname,
          error: err instanceof Error ? err.message : String(err),
        })
      );
      return Response.json(
        { error: "Terjadi gangguan saat memuat sumber daya aplikasi." },
        { status: 500 }
      );
    }
  },
};
