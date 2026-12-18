import type { NextConfig } from "next";
import path from "node:path";

const config: NextConfig = { output: "export", devIndicators: false, turbopack: { root: path.resolve(".") } };
export default config;
