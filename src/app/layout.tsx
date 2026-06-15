import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Intrusion Window Finder",
  description: "Upload a video and review the time windows where a person figure was detected.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col bg-white">{children}</body>
    </html>
  );
}
