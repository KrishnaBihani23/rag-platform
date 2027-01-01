/**
 * The widget app, inside the iframe.
 *
 * Preact rather than React because this ships to strangers' phones on Indian
 * mobile networks: ~4 KB of runtime against ~45 KB buys nothing in capability
 * for a panel this size.
 *
 * The iframe holds BOTH the launcher bubble and the panel, and tells the loader
 * what size to be. One frame rather than two means one thing to position, one
 * z-index, and no possibility of the bubble and the panel disagreeing about
 * where they are.
 *
 * TRUST: the only messages acted on are those from window.parent, from the
 * expected origin, with the expected shape. Model output and citation text go
 * through safeText and never innerHTML.
 */

import { render } from 'preact';
import { useCallback, useEffect, useMemo, useRef, useState } from 'preact/hooks';

import {
  type AnswerStatus,
  type Citation,
  type Session,
  type Stage,
  type WidgetConfig,
  WidgetError,
  loadHistory,
  refreshSession,
  sendFeedback,
  streamChat,
  submitLead,
} from './api';
import { accentFor } from './contrast';
import { parseHostMessage } from './protocol';
import { isSafeLink, renderAnswer, renderCitationLink } from './safeText';
import { strings } from './strings';
import './widget.css';

const MAX_MESSAGE_CHARS = 500;
// How long a visitor's conversation is remembered. Long enough to survive a
// page navigation and a lunch break; short enough that a shared computer does
// not show the next person what the last one asked.
const CONVERSATION_TTL_MS = 24 * 60 * 60 * 1000;
const STORAGE_KEY = 'rag-widget-state';

interface Turn {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  status?: AnswerStatus;
  citations?: Citation[];
  streaming?: boolean;
  stage?: Stage;
  feedback?: 'up' | 'down' | null;
}

// --- storage ------------------------------------------------------------
// The IFRAME's localStorage, which is our own origin - the loader never touches
// the host page's storage. Wrapped because Safari in private mode throws on
// access, and a chatbot must not fail to open because storage is unavailable.

interface StoredState {
  visitorId?: string;
  conversationId?: string | null;
  savedAt?: number;
}

function readState(): StoredState {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as StoredState;
    if (parsed.savedAt && Date.now() - parsed.savedAt > CONVERSATION_TTL_MS) {
      // Expired: keep the visitor id (it is just a grouping key) and drop the
      // conversation, so a shared machine does not surface an old chat.
      return { visitorId: parsed.visitorId };
    }
    return parsed;
  } catch {
    return {};
  }
}

function writeState(state: StoredState): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...state, savedAt: Date.now() }));
  } catch {
    // Private mode. The widget works, it just forgets between page loads.
  }
}

// --- parent messaging -----------------------------------------------------

function postToParent(message: Record<string, unknown>): void {
  // The parent's origin is not knowable from inside the frame (and reading
  // document.referrer would be guessing), so '*' is used for OUTBOUND messages
  // only. Nothing sensitive goes up: the payload is a size hint and a visitor id
  // that the parent already relayed down. The INBOUND direction - where the
  // token travels - is strictly checked.
  window.parent.postMessage({ source: 'rag-widget', ...message }, '*');
}

// --- answer rendering -------------------------------------------------------

/**
 * Renders answer text into a host element with DOM nodes, never innerHTML.
 *
 * A ref callback rather than JSX because the whole point is that the string is
 * never interpreted as markup; Preact's own text interpolation would also be
 * safe, but it cannot express "paragraphs, bullets and bold, nothing else".
 */
function AnswerText({ text }: { text: string }) {
  const host = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    node.textContent = '';
    node.appendChild(renderAnswer(text));
  }, [text]);

  return <div class="rw-answer" ref={host} />;
}

function Citations({ citations }: { citations: Citation[] }) {
  const host = useRef<HTMLUListElement | null>(null);

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    node.textContent = '';

    for (const citation of citations) {
      const item = document.createElement('li');
      item.className = 'rw-citation';

      const badge = document.createElement('span');
      badge.className = 'rw-citation-n';
      badge.appendChild(document.createTextNode(String(citation.n)));
      item.appendChild(badge);

      const body = document.createElement('div');
      const label =
        citation.title || citation.filename || citation.heading_path || strings.sourcesLabel;
      // renderCitationLink returns a plain text node when the URL is not
      // http/https, so an unsafe citation is simply not clickable.
      body.appendChild(renderCitationLink(citation.url, label));

      const meta: string[] = [];
      if (citation.page_start) meta.push(`page ${citation.page_start}`);
      else if (citation.heading_path && citation.heading_path !== label) {
        meta.push(citation.heading_path);
      }
      if (meta.length) {
        const small = document.createElement('span');
        small.className = 'rw-citation-meta';
        small.appendChild(document.createTextNode(meta.join(' · ')));
        body.appendChild(small);
      }

      // "Show more": the cited text, up to the 1,000 characters the answer
      // carried with it. Built with createElement and textContent rather than
      // innerHTML for the same reason everything else here is - this is model
      // output rendered inside somebody else's page.
      const expanded = citation.expanded || citation.snippet;
      if (expanded) {
        const quote = document.createElement('p');
        quote.className = 'rw-citation-quote';
        quote.textContent = citation.snippet;
        body.appendChild(quote);

        if (expanded.length > citation.snippet.length) {
          const toggle = document.createElement('button');
          toggle.type = 'button';
          toggle.className = 'rw-citation-more';
          toggle.textContent = strings.showMore;
          let open = false;
          toggle.addEventListener('click', () => {
            open = !open;
            quote.textContent = open ? expanded : citation.snippet;
            toggle.textContent = open ? strings.showLess : strings.showMore;
          });
          body.appendChild(toggle);
        }
      }

      item.appendChild(body);
      node.appendChild(item);
    }
  }, [citations]);

  if (!citations.length) return null;
  return <ul class="rw-citations" aria-label={strings.sourcesLabel} ref={host} />;
}

// --- lead form -----------------------------------------------------------------

function LeadForm({
  config,
  session,
  conversationId,
  accent,
  onDone,
}: {
  config: WidgetConfig;
  session: Session;
  conversationId: string | null;
  accent: { background: string; text: string };
  onDone: () => void;
}) {
  const [name, setName] = useState('');
  const [phone, setPhone] = useState('');
  const [email, setEmail] = useState('');
  const [course, setCourse] = useState('');
  const [consent, setConsent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [done, setDone] = useState(false);

  const fields = config.lead_form.fields;

  async function submit(event: Event): Promise<void> {
    event.preventDefault();
    setError(null);

    // Checked here as well as on the server, so a visitor is told what is wrong
    // without a round trip. The server is still the one that decides.
    if (!name.trim()) return setError(strings.leadNameRequired);
    const digits = phone.replace(/\D/g, '').replace(/^91(?=\d{10}$)/, '');
    if (digits.length !== 10 || !'6789'.includes(digits[0])) {
      return setError(strings.leadPhoneInvalid);
    }
    if (email.trim() && !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email.trim())) {
      return setError(strings.leadEmailInvalid);
    }
    if (!consent) return setError(strings.leadConsentRequired);

    setSending(true);
    try {
      await submitLead(session, {
        name: name.trim(),
        phone: digits,
        email: email.trim() || undefined,
        course_interest: course.trim() || undefined,
        conversation_id: conversationId,
        // The host page's URL, relayed by the loader. Useful to an institute:
        // an enquiry from the fees page is a different conversation from one
        // off the home page.
        page_url: document.referrer || undefined,
      });
      setDone(true);
    } catch (caught) {
      setError(caught instanceof WidgetError ? caught.friendly : strings.errorGeneric);
    } finally {
      setSending(false);
    }
  }

  if (done) {
    return (
      <div class="rw-lead rw-lead-done" role="status">
        <p>{strings.leadSuccess}</p>
        <button type="button" class="rw-link" onClick={onDone}>
          {strings.closeLabel}
        </button>
      </div>
    );
  }

  return (
    <form class="rw-lead" onSubmit={submit} noValidate>
      <p class="rw-lead-intro">{strings.leadIntro}</p>

      <label class="rw-field">
        <span>{strings.leadName}</span>
        <input
          value={name}
          onInput={(e) => setName((e.target as HTMLInputElement).value)}
          autocomplete="name"
          required
        />
      </label>

      <label class="rw-field">
        <span>{strings.leadPhone}</span>
        <input
          value={phone}
          onInput={(e) => setPhone((e.target as HTMLInputElement).value)}
          type="tel"
          inputMode="numeric"
          autocomplete="tel"
          required
        />
      </label>

      {fields.includes('email') && (
        <label class="rw-field">
          <span>{strings.leadEmail}</span>
          <input
            value={email}
            onInput={(e) => setEmail((e.target as HTMLInputElement).value)}
            type="email"
            autocomplete="email"
          />
        </label>
      )}

      {fields.includes('course_interest') && (
        <label class="rw-field">
          <span>{strings.leadCourse}</span>
          <input value={course} onInput={(e) => setCourse((e.target as HTMLInputElement).value)} />
        </label>
      )}

      <label class="rw-consent">
        <input
          type="checkbox"
          checked={consent}
          onChange={(e) => setConsent((e.target as HTMLInputElement).checked)}
        />
        {/* The exact text the server stores on the lead. */}
        <span>{config.lead_form.consent_text}</span>
      </label>

      {error && (
        <p class="rw-error" role="alert">
          {error}
        </p>
      )}

      <button
        type="submit"
        class="rw-primary"
        disabled={sending}
        style={{ background: accent.background, color: accent.text }}
      >
        {strings.leadSubmit}
      </button>
    </form>
  );
}

// --- the panel ---------------------------------------------------------------

function Widget({ config }: { config: WidgetConfig }) {
  // `?open=1` is how the dashboard's Preview tab asks for the panel to start
  // open. A display hint only: it grants nothing and changes no behaviour.
  const [open, setOpen] = useState(
    () => new URLSearchParams(window.location.search).get('open') === '1',
  );
  const [session, setSession] = useState<Session | null>(null);
  const [sessionFailed, setSessionFailed] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [leadOpen, setLeadOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [commentFor, setCommentFor] = useState<string | null>(null);
  const [comment, setComment] = useState('');
  const [thanksFor, setThanksFor] = useState<string | null>(null);

  const conversationId = useRef<string | null>(readState().conversationId ?? null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const refreshedOnce = useRef(false);

  const accent = useMemo(() => accentFor(config.primary_colour), [config.primary_colour]);

  // --- the session, handed down by the loader --------------------------
  useEffect(() => {
    const stored = readState();
    // Tell the loader the visitor id we already have, so a returning visitor
    // keeps their conversation. It owns the network call; we own the id.
    postToParent({ type: 'visitor', visitorId: stored.visitorId || newVisitorId() });

    function onMessage(event: MessageEvent): void {
      // Only from our own parent, and only with our shape: without both checks
      // any frame on the page could hand us a token.
      const data = parseHostMessage(event, window.parent);
      if (!data) return;

      if (data.type === 'session') {
        const visitorId = data.visitorId || stored.visitorId || '';
        writeState({ visitorId, conversationId: conversationId.current });
        setSession({
          token: data.token,
          // ALWAYS this frame's own origin, whatever the loader says. The frame's
          // CSP is connect-src 'self', so a different base would be blocked
          // anyway - and honouring a value from a message would let the page that
          // embeds us choose where the visitor's token is sent. The widget host
          // is routed to the same app, so /w/v1 is here.
          apiBase: '',
          visitorId,
        });
        setSessionFailed(false);
      } else {
        // A refused origin or an unpublished bot. Nothing is rendered at all: a
        // visitor should not see a broken chatbot, and the site owner should
        // hear about it from their dashboard.
        setSessionFailed(true);
      }
    }

    window.addEventListener('message', onMessage);
    postToParent({ type: 'ready' });
    return () => window.removeEventListener('message', onMessage);
  }, []);

  // --- earlier messages, when there are any -----------------------------
  useEffect(() => {
    if (!session || !conversationId.current || turns.length) return;
    void loadHistory(session, conversationId.current)
      .then((history) => {
        if (!history.messages.length) return;
        setTurns(
          history.messages.map((message) => ({
            id: message.id,
            role: message.role,
            text: message.content,
            status: message.answer_status ?? undefined,
            feedback: message.feedback,
          })),
        );
      })
      .catch(() => {
        // A conversation that has gone is not an error worth showing: the
        // visitor gets a fresh chat.
        conversationId.current = null;
      });
  }, [session]);

  // --- the loader needs to know how big to be ---------------------------
  useEffect(() => {
    postToParent({ type: 'resize', open });
  }, [open]);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns]);

  // --- Esc closes, and focus stays inside while open --------------------
  useEffect(() => {
    if (!open) return;
    function onKeyDown(event: KeyboardEvent): void {
      if (event.key === 'Escape') {
        event.stopPropagation();
        setOpen(false);
        return;
      }
      if (event.key !== 'Tab') return;
      const panel = panelRef.current;
      if (!panel) return;
      const focusable = panel.querySelectorAll<HTMLElement>(
        'button, [href], input, textarea, select, [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    document.addEventListener('keydown', onKeyDown, true);
    return () => document.removeEventListener('keydown', onKeyDown, true);
  }, [open]);

  const ask = useCallback(
    async (question: string, retriedFresh = false) => {
      const text = question.trim();
      if (!text || !session || busy) return;
      if (text.length > MAX_MESSAGE_CHARS) {
        setError(strings.errorTooLong(MAX_MESSAGE_CHARS));
        return;
      }

      setError(null);
      setDraft('');
      setBusy(true);

      const localId = `local-${Date.now()}`;
      setTurns((current) => [
        ...current,
        { id: `${localId}-u`, role: 'user', text },
        { id: localId, role: 'assistant', text: '', streaming: true },
      ]);

      const controller = new AbortController();
      abortRef.current = controller;

      // Set when the server says the stored conversation is gone. Acted on AFTER
      // the stream returns rather than from inside the handler: retrying from the
      // handler would start the new request while this one's `finally` is still
      // to run, and that `finally` would then clear the new request's busy flag.
      let conversationGone = false;
      let handedOff = false;

      const handlers = {
        onMeta: (meta: { conversation_id: string }) => {
          conversationId.current = meta.conversation_id;
          writeState({ visitorId: session.visitorId, conversationId: meta.conversation_id });
        },
        onStage: (stage: Stage) =>
          setTurns((c) => c.map((t) => (t.id === localId ? { ...t, stage } : t))),
        onToken: (chunk: string) =>
          setTurns((c) => c.map((t) => (t.id === localId ? { ...t, text: t.text + chunk } : t))),
        onFinal: (final: {
          answer: string;
          citations: Citation[];
          answer_status: AnswerStatus;
          message_id: string;
        }) =>
          setTurns((c) =>
            c.map((t) =>
              t.id === localId
                ? {
                    ...t,
                    // Replaced, not appended: citation validation can renumber
                    // the markers or swap the whole answer for the fallback.
                    id: final.message_id,
                    text: final.answer,
                    citations: final.citations,
                    status: final.answer_status,
                    streaming: false,
                    feedback: null,
                  }
                : t,
            ),
          ),
        onError: (caught: WidgetError) => {
          setTurns((c) => c.filter((t) => t.id !== localId));
          if (caught.status === 404 && conversationId.current && !retriedFresh) {
            // A conversation that has been cleaned up is normal, and the visitor
            // should simply get a fresh chat rather than an error.
            conversationGone = true;
            return;
          }
          setError(caught.friendly);
        },
      };

      try {
        await streamChat(
          session,
          { message: text, conversation_id: conversationId.current },
          handlers,
          controller.signal,
        );
        if (conversationGone) {
          conversationId.current = null;
          writeState({ visitorId: session.visitorId, conversationId: null });
          handedOff = true;
          setBusy(false);
          setTurns((c) => c.filter((t) => t.id !== `${localId}-u`));
          void ask(text, true);
          return;
        }
      } catch (caught) {
        // An expired token is refreshed silently, ONCE. A second failure means
        // something else is wrong and the visitor is told to reload rather than
        // watching it retry forever.
        if (
          caught instanceof WidgetError &&
          caught.code === 'token_invalid' &&
          !refreshedOnce.current
        ) {
          refreshedOnce.current = true;
          try {
            const token = await refreshSession(session);
            setSession({ ...session, token });
            setTurns((c) => c.filter((t) => t.id !== localId));
            setBusy(false);
            void ask(text);
            return;
          } catch {
            setError(strings.errorExpired);
          }
        } else {
          setError(caught instanceof WidgetError ? caught.friendly : strings.errorGeneric);
        }
        setTurns((c) => c.filter((t) => t.id !== localId));
      } finally {
        if (!handedOff) setBusy(false);
        abortRef.current = null;
      }
    },
    [session, busy],
  );

  async function rate(messageId: string, rating: 'up' | 'down'): Promise<void> {
    if (!session) return;
    setTurns((c) => c.map((t) => (t.id === messageId ? { ...t, feedback: rating } : t)));
    if (rating === 'down') setCommentFor(messageId);
    try {
      await sendFeedback(session, messageId, rating);
    } catch {
      // Feedback is a nicety: a failure must not interrupt the conversation.
    }
  }

  async function sendComment(): Promise<void> {
    if (!session || !commentFor) return;
    const text = comment.trim();
    const rated = commentFor;
    setCommentFor(null);
    setComment('');
    if (!text) return;
    setThanksFor(rated);
    try {
      await sendFeedback(session, commentFor, 'down', text);
    } catch {
      /* as above */
    }
  }

  function startNewChat(): void {
    abortRef.current?.abort();
    conversationId.current = null;
    writeState({ visitorId: session?.visitorId, conversationId: null });
    setTurns([]);
    setError(null);
    setLeadOpen(false);
  }

  // A refused origin renders nothing at all.
  if (sessionFailed) return null;

  const lastAnswer = [...turns].reverse().find((t) => t.role === 'assistant' && !t.streaming);
  const offerCounsellor = config.lead_form.enabled && lastAnswer?.status === 'no_info';

  if (!open) {
    return (
      <button
        type="button"
        class={`rw-launcher rw-${config.position}`}
        style={{ background: accent.background, color: accent.text }}
        aria-label={config.launcher_label || strings.launcherOpen}
        onClick={() => setOpen(true)}
      >
        {config.logo_url ? (
          <img src={config.logo_url} alt="" class="rw-launcher-logo" />
        ) : (
          <svg viewBox="0 0 24 24" width="26" height="26" aria-hidden="true" fill="currentColor">
            <path d="M12 3C7 3 3 6.6 3 11c0 2.2 1 4.2 2.7 5.6L5 21l4.3-2.2c.9.2 1.8.3 2.7.3 5 0 9-3.6 9-8s-4-8-9-8z" />
          </svg>
        )}
      </button>
    );
  }

  return (
    <div
      class="rw-panel"
      role="dialog"
      aria-modal="true"
      aria-label={`${config.display_name} ${strings.panelTitle}`}
      ref={panelRef}
    >
      <header class="rw-header" style={{ background: accent.background, color: accent.text }}>
        {config.logo_url && <img src={config.logo_url} alt="" class="rw-header-logo" />}
        <h1 class="rw-title">{config.display_name}</h1>
        <button
          type="button"
          class="rw-icon-button"
          aria-label={strings.newChatLabel}
          title={strings.newChat}
          onClick={startNewChat}
          style={{ color: accent.text }}
        >
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="currentColor">
            <path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2" fill="none" />
          </svg>
        </button>
        <button
          type="button"
          class="rw-icon-button"
          aria-label={strings.launcherClose}
          onClick={() => setOpen(false)}
          style={{ color: accent.text }}
        >
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none">
            <path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="2" />
          </svg>
        </button>
      </header>

      <div class="rw-messages">
        {!turns.length && (
          <>
            <div class="rw-bubble rw-from-bot">
              <AnswerText text={config.welcome_message} />
            </div>
            {config.suggested_questions.length > 0 && (
              <div class="rw-chips">
                {config.suggested_questions.map((question) => (
                  <button
                    key={question}
                    type="button"
                    class="rw-chip"
                    onClick={() => void ask(question)}
                  >
                    {question}
                  </button>
                ))}
              </div>
            )}
          </>
        )}

        {turns.map((turn) =>
          turn.role === 'user' ? (
            <div key={turn.id} class="rw-bubble rw-from-you">
              <span class="rw-sr">{strings.messageFromYou}: </span>
              {turn.text}
            </div>
          ) : (
            <div key={turn.id} class="rw-bubble rw-from-bot">
              <span class="rw-sr">{strings.messageFromBot}: </span>
              {turn.streaming && !turn.text ? (
                <p class="rw-stage" aria-live="polite">
                  {turn.stage === 'reading'
                    ? strings.stageReading
                    : turn.stage === 'writing'
                      ? strings.stageWriting
                      : strings.stageSearching}
                </p>
              ) : (
                <AnswerText text={turn.text} />
              )}
              {turn.citations && <Citations citations={turn.citations} />}

              {!turn.streaming && turn.text && (
                <div class="rw-feedback">
                  <button
                    type="button"
                    class={`rw-icon-button ${turn.feedback === 'up' ? 'rw-active' : ''}`}
                    aria-label={strings.helpful}
                    aria-pressed={turn.feedback === 'up'}
                    onClick={() => void rate(turn.id, 'up')}
                  >
                    ▲
                  </button>
                  <button
                    type="button"
                    class={`rw-icon-button ${turn.feedback === 'down' ? 'rw-active' : ''}`}
                    aria-label={strings.notHelpful}
                    aria-pressed={turn.feedback === 'down'}
                    onClick={() => void rate(turn.id, 'down')}
                  >
                    ▼
                  </button>
                </div>
              )}

              {thanksFor === turn.id && commentFor !== turn.id && (
                <p class="rw-thanks" role="status">
                  {strings.feedbackThanks}
                </p>
              )}

              {commentFor === turn.id && (
                <div class="rw-comment">
                  <textarea
                    value={comment}
                    placeholder={strings.commentPlaceholder}
                    maxLength={500}
                    onInput={(e) => setComment((e.target as HTMLTextAreaElement).value)}
                  />
                  <div class="rw-comment-actions">
                    <button type="button" class="rw-link" onClick={() => setCommentFor(null)}>
                      {strings.commentSkip}
                    </button>
                    <button type="button" class="rw-link" onClick={() => void sendComment()}>
                      {strings.commentSubmit}
                    </button>
                  </div>
                </div>
              )}
            </div>
          ),
        )}

        {offerCounsellor && !leadOpen && (
          <div class="rw-nudge">
            <p>{strings.noInfoPrompt}</p>
            <button
              type="button"
              class="rw-primary"
              style={{ background: accent.background, color: accent.text }}
              onClick={() => setLeadOpen(true)}
            >
              {strings.talkToCounsellor}
            </button>
          </div>
        )}

        {leadOpen && session && (
          <LeadForm
            config={config}
            session={session}
            conversationId={conversationId.current}
            accent={accent}
            onDone={() => setLeadOpen(false)}
          />
        )}

        {error && (
          <p class="rw-error" role="alert">
            {error}
          </p>
        )}
        <div ref={bottomRef} />
      </div>

      <form
        class="rw-composer"
        onSubmit={(event) => {
          event.preventDefault();
          void ask(draft);
        }}
      >
        <textarea
          ref={inputRef}
          class="rw-input"
          value={draft}
          rows={1}
          maxLength={MAX_MESSAGE_CHARS}
          placeholder={strings.inputPlaceholder}
          aria-label={strings.inputPlaceholder}
          disabled={!session}
          onInput={(e) => setDraft((e.target as HTMLTextAreaElement).value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault();
              void ask(draft);
            }
          }}
        />
        <button
          type="submit"
          class="rw-send"
          aria-label={strings.sendLabel}
          disabled={!session || busy || !draft.trim()}
          style={{ background: accent.background, color: accent.text }}
        >
          ➤
        </button>
      </form>

      <footer class="rw-footer">
        <span class="rw-count">
          {strings.charactersRemaining(MAX_MESSAGE_CHARS - draft.length)}
        </span>
        {config.lead_form.enabled && (
          <button type="button" class="rw-link" onClick={() => setLeadOpen(true)}>
            {strings.talkToCounsellor}
          </button>
        )}
      </footer>
    </div>
  );
}

function newVisitorId(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

// --- boot ---------------------------------------------------------------------

async function start(): Promise<void> {
  const body = document.body;
  const siteKey = body.dataset.siteKey || '';
  const apiBase = body.dataset.api || '';
  if (!siteKey) return;

  let config: WidgetConfig;
  try {
    const response = await fetch(`${apiBase}/w/v1/config/${encodeURIComponent(siteKey)}`);
    if (!response.ok) return;
    config = (await response.json()) as WidgetConfig;
  } catch {
    return;
  }
  if (config.enabled === false) return;

  // A logo URL from the API is still checked here: it is rendered in an <img>,
  // and the only valid value is a path this app serves.
  if (config.logo_url && !config.logo_url.startsWith('/w/v1/assets/')) {
    config.logo_url = null;
  }

  const root = document.getElementById('root');
  if (root) render(<Widget config={config} />, root);
}

void start();

export { AnswerText, Citations, isSafeLink };
