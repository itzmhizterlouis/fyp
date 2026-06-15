/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    serverComponentsExternalPackages: [
      "ffmpeg-static",
      "@huggingface/transformers",
      "jimp",
      "onnxruntime-node",
    ],
  },
};

export default nextConfig;
