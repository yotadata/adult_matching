'use client';

import { useEffect, useState } from 'react';
import AuthModal from './auth/AuthModal';
import LikedVideosDrawer from './LikedVideosDrawer';
import { supabase } from '@/lib/supabase';
import { trackEvent } from '@/lib/analytics';

export default function GlobalModals() {
  const [isAuthOpen, setIsAuthOpen] = useState(false);
  const [authInitialTab, setAuthInitialTab] = useState<'login' | 'register'>('login');
  const [registerReason, setRegisterReason] = useState<'taste' | 'lists' | null>(null);

  const [isLikedOpen, setIsLikedOpen] = useState(false);

  useEffect(() => {
    const authHandler = () => {
      setAuthInitialTab('login');
      setRegisterReason(null);
      setIsAuthOpen(true);
      trackEvent('auth_modal_open', { tab: 'login' });
    };
    const registerHandler = (e: Event) => {
      setAuthInitialTab('register');
      setRegisterReason((e as CustomEvent<{ reason?: string }>).detail?.reason === 'lists' ? 'lists' : 'taste');
      setIsAuthOpen(true);
      trackEvent('auth_modal_open', { tab: 'register' });
      trackEvent('signup_modal_shown');
    };
    const likedHandler = () => setIsLikedOpen(true);

    window.addEventListener('open-auth-modal', authHandler as EventListener);
    window.addEventListener('open-register-modal', registerHandler as EventListener);
    window.addEventListener('open-liked-drawer', likedHandler as EventListener);

    const { data: listener } = supabase.auth.onAuthStateChange((_e, session) => {
      if (session?.user) setIsAuthOpen(false);
    });

    return () => {
      window.removeEventListener('open-auth-modal', authHandler as EventListener);
      window.removeEventListener('open-register-modal', registerHandler as EventListener);
      window.removeEventListener('open-liked-drawer', likedHandler as EventListener);
      listener.subscription.unsubscribe();
    };
  }, []);

  return (
    <>
      <AuthModal
        isOpen={isAuthOpen}
        onClose={() => {
          trackEvent('signup_modal_dismissed', { tab: authInitialTab });
          setIsAuthOpen(false);
        }}
        initialTab={authInitialTab}
        registerNotice={registerReason ? (
          <>
            <p className="mb-1">
              {registerReason === 'lists'
                ? '・好きな作品をリストにまとめて公開するには、アカウント登録が必要です。'
                : '・AIにあなたの好みを記憶させるため、アカウント登録が必要です。'}
            </p>
            <p>・登録時に個人情報やクレジットカード情報を求めることはありません。</p>
          </>
        ) : undefined}
      />
      <LikedVideosDrawer isOpen={isLikedOpen} onClose={() => setIsLikedOpen(false)} />
    </>
  );
}

