import { fileURLToPath, URL } from "node:url";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "VITE_");
  const target = env.VITE_API_PROXY_TARGET || "http://127.0.0.1:8000";
  const proxy = Object.fromEntries(
    ["/ask", "/search", "/compare", "/banks", "/health"].map((path) => [
      path,
      { target, changeOrigin: true },
    ]),
  );

  return {
    plugins: [react()],
    resolve: {
      alias: {
        "@": fileURLToPath(new URL("./src", import.meta.url)),
      },
    },
    server: { proxy },
    preview: { proxy },
  };
});
