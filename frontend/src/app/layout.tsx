import type { Metadata, Viewport } from "next";
import { Familjen_Grotesk, IBM_Plex_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const familjen = Familjen_Grotesk({
  subsets: ["latin"],
  weight: ["500", "600"],
  variable: "--font-familjen",
  display: "swap",
});

const ibmPlexSans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-plex",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-jetbrains",
  display: "swap",
});

export const metadata: Metadata = {
  title: "NeuroRoute // SNH-AI-02 Inference Observability Console",
  description:
    "Live 6-component execution DAG trace debugger, confidence gate inspector, and LinUCB contextual bandit telemetry console.",
};

// Draw under notches and home indicators; the header, gutters and footer pad themselves with safe-area insets.
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${familjen.variable} ${ibmPlexSans.variable} ${jetbrainsMono.variable}`}>
      <body className="min-h-dvh bg-(--color-paper-2) text-(--color-ink)">{children}</body>
    </html>
  );
}
