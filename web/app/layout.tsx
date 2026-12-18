import type { Metadata } from "next";
import "./style.css";

export const metadata: Metadata = {
  title: "CleanFrame",
  description: "Local video watermark restoration",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
