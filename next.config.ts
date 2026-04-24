import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Keep onnxruntime / sharp out of the server bundle: transformers.js runs
  // only in the browser in this project.
  serverExternalPackages: [
    "@huggingface/transformers",
    "onnxruntime-node",
    "sharp",
  ],
  turbopack: {
    root: path.resolve(__dirname),
  },
};

export default nextConfig;
