import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const gateway = process.env.ROBOVERSE_GATEWAY ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    fs: { allow: [".."] },
    proxy: { "/api": gateway, "/v1": gateway, "/health": gateway },
  },
});
