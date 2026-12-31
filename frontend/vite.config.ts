import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const robot = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": robot, "/assets/panda": robot, "/ws": { target: robot, ws: true } },
  },
  build: { chunkSizeWarningLimit: 900 },
});
