import { Route, Routes } from 'react-router';

import { AppShell } from '@/components/AppShell';
import { RedirectIfAuthenticated, RequireAuth } from '@/components/RequireAuth';
import { ChatbotPage } from '@/pages/Chatbot';
import { ComingSoonPage } from '@/pages/ComingSoon';
import { LeadsPage } from '@/pages/Leads';
import { SettingsPage } from '@/pages/Settings';
import { LoginPage } from '@/pages/Login';
import { OverviewPage } from '@/pages/Overview';
import { SignupPage } from '@/pages/Signup';
import { SourcesPage } from '@/pages/Sources';
import { VerifyEmailPage } from '@/pages/VerifyEmail';

export function App() {
  return (
    <Routes>
      {/* Verification links are opened from an email, possibly while signed out. */}
      <Route path="/verify-email" element={<VerifyEmailPage />} />

      <Route element={<RedirectIfAuthenticated />}>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/signup" element={<SignupPage />} />
      </Route>

      <Route element={<RequireAuth />}>
        <Route element={<AppShell />}>
          <Route index element={<OverviewPage />} />
          <Route path="/sources" element={<SourcesPage />} />
          <Route path="/chatbot" element={<ChatbotPage />} />
          <Route path="/leads" element={<LeadsPage />} />
          <Route path="/conversations" element={<ComingSoonPage title="Conversations" />} />
          <Route path="/analytics" element={<ComingSoonPage title="Analytics" />} />
          <Route path="/settings" element={<SettingsPage />} />
        </Route>
      </Route>

      <Route path="*" element={<ComingSoonPage title="Page not found" />} />
    </Routes>
  );
}
