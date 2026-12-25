import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'プライバシーポリシー',
  description: '性癖ラボが収集する情報、利用目的、外部サービスへの送信について説明します。',
  alternates: { canonical: '/privacy' },
};

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="text-base font-bold text-[#e6edf3]">{title}</h2>
      {children}
    </section>
  );
}

export default function PrivacyPage() {
  return (
    <main className="max-w-2xl mx-auto px-4 py-10 space-y-8 text-sm leading-relaxed text-[#8b949e]">
      <h1 className="text-xl font-bold text-[#e6edf3]">プライバシーポリシー</h1>
      <p>性癖ラボ（以下「当サービス」）は、利用者の情報を次のとおり取り扱います。</p>

      <Section title="1. 収集する情報">
        <ul className="list-disc pl-5 space-y-1">
          <li>登録情報: ユーザー ID、パスワード（暗号化して保存）、表示名、任意で入力するプロフィール</li>
          <li>利用情報: いいね・除外などの操作、作成したリスト、除外するタグ</li>
          <li>診断の情報: 回答内容、性別の選択、診断結果（未登録の場合はブラウザごとの識別子と一緒に保存）</li>
          <li>ブラウザに保存する情報: ログイン状態、未ログイン時の操作履歴（ログインするとアカウントに引き継ぎます）、表示の設定、リストへのいいねに使う識別子</li>
        </ul>
      </Section>

      <Section title="2. 利用目的">
        <ul className="list-disc pl-5 space-y-1">
          <li>サービスの提供と、好みに合わせたおすすめの表示</li>
          <li>利用状況の分析とサービスの改善</li>
          <li>不具合の調査、不正利用の防止、問い合わせへの対応</li>
        </ul>
      </Section>

      <Section title="3. アクセス解析（Google アナリティクス）">
        <p>当サービスは、利用状況の分析に Google アナリティクスを使っています。Cookie などを使い、次の情報が Google に送信されます。</p>
        <ul className="list-disc pl-5 space-y-1">
          <li>閲覧したページの URL（作品・出演者などのページの URL には、それを識別する番号が含まれます）、参照元</li>
          <li>ブラウザや端末の種類、おおよその地域</li>
          <li>画面の表示、クリック、登録、ログイン、いいね、リストの操作などの記録</li>
          <li>外部サイトへのリンクを押した場合の、リンク先の URL（作品の番号を含むことがあります）</li>
          <li>ログイン中は、利用者ごとに割り当てた内部の識別番号</li>
        </ul>
        <p>
          内部の識別番号は、当サービスが持つアカウントの情報と結び付けることができます。同じブラウザでは、ログインする前の利用状況が、ログイン後の情報と結び付くことがあります。
        </p>
        <p>メールアドレス、表示名、作品名は、アクセス解析に送信しないようにしています。当サービスは広告配信のためにこの情報を使いません。</p>
        <p>
          Google による情報の取り扱いは
          <a href="https://policies.google.com/technologies/partner-sites?hl=ja" target="_blank" rel="noopener noreferrer" className="text-violet-400 underline mx-1">
            Google のサービスを使用するサイトから収集した情報の利用
          </a>
          をご覧ください。
        </p>
      </Section>

      <Section title="4. その他の外部サービス">
        <ul className="list-disc pl-5 space-y-1">
          <li>Supabase: アカウントと利用情報の保存</li>
          <li>Vercel: サイトの配信（アクセス記録を含みます）</li>
          <li>Sentry: エラーが起きたときの調査（画面の操作の記録を含むことがあります。文字と画像は伏せます）</li>
          <li>FANZA（DMM）、MGS: サンプル動画の再生と購入ページへのリンク。これらの事業者が Cookie を使うことがあり、リンクにはアフィリエイトの識別子が付きます</li>
        </ul>
      </Section>

      <Section title="5. 公開される情報">
        <p>公開用のページには、表示名、ユーザー ID、プロフィール、公開するリストが表示され、誰でも閲覧できます。</p>
      </Section>

      <Section title="6. 削除の依頼と問い合わせ">
        <p>アカウントや情報の削除を希望する場合は、ユーザー ID を添えてご連絡ください。</p>
        <p>連絡先:（公開前に記入）</p>
      </Section>

      <Section title="7. 改定">
        <p>内容を変更する場合は、このページに掲載します。</p>
        <p>制定日:（公開前に記入）</p>
      </Section>
    </main>
  );
}
