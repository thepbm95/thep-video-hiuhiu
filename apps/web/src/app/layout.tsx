import type { Metadata } from "next";
import AppShell from "@/components/AppShell";
import { AuthProvider } from "@/features/auth/AuthContext";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Video Studio - Dựng video dọc AI cục bộ",
  description: "Hệ thống AI tự động hóa dựng video dọc 9:16 từ kho clip nguồn của bạn",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="vi" className="dark">
      <body className="bg-slate-950 text-slate-100 min-h-screen flex flex-col antialiased selection:bg-orange-500/30 selection:text-orange-200">
        <AuthProvider>
          <AppShell>{children}</AppShell>
        </AuthProvider>
      </body>
    </html>
  );
}
