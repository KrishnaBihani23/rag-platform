/**
 * Chatbot -> Settings: everything a customer configures about their widget.
 *
 * The form holds a LOCAL copy of the settings and saves them in one request.
 * Nothing applies as you type, because "Live" means visitors on a real website
 * see it - a half-edited colour or an unsaved domain list must never be
 * published by accident.
 *
 * Viewers see every field but cannot change any of them: the API refuses their
 * writes regardless, and the form says so rather than leaving a disabled button
 * unexplained.
 */

import { useEffect, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2, Upload } from 'lucide-react';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { ApiError, api } from '@/lib/api';
import type {
  LeadField,
  Strictness,
  WidgetConfigValues,
  WidgetSettingsBody,
} from '@/lib/api';
import { cn } from '@/lib/utils';

const MAX_QUESTIONS = 4;
const MAX_LOGO_BYTES = 500 * 1024;
const OPTIONAL_LEAD_FIELDS: { value: LeadField; label: string }[] = [
  { value: 'email', label: 'Email address' },
  { value: 'course_interest', label: 'Course they are interested in' },
];

function errorText(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return 'Something went wrong. Please try again.';
}

/** The picked colour must be a hex triple or sextet; anything else is not saved. */
function isHex(value: string): boolean {
  return /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.test(value.trim());
}

export function WidgetSettingsTab({ botId, canEdit }: { botId: string; canEdit: boolean }) {
  const queryClient = useQueryClient();
  const settings = useQuery({
    queryKey: ['widget-settings', botId],
    queryFn: () => api.widgetSettings(botId),
  });

  const [form, setForm] = useState<WidgetSettingsBody | null>(null);
  // One entry per line, exactly as typed; normalised by the server on save.
  const [domainsText, setDomainsText] = useState('');
  const [saved, setSaved] = useState(false);
  const [logoError, setLogoError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);

  // Seeded once from the server. Re-seeding on every refetch would throw away
  // whatever the customer had typed since.
  useEffect(() => {
    if (settings.data && !form) {
      setForm({
        config: settings.data.config,
        allowed_domains: settings.data.allowed_domains,
        status: settings.data.status,
      });
      setDomainsText(settings.data.allowed_domains.join('\n'));
    }
  }, [settings.data, form]);

  const save = useMutation({
    mutationFn: (body: WidgetSettingsBody) => api.saveWidgetSettings(botId, body),
    onSuccess: (response) => {
      setSaved(true);
      setForm({
        config: response.config,
        allowed_domains: response.allowed_domains,
        status: response.status,
      });
      // Show what the server actually stored, not what was typed: "example.com"
      // comes back as "https://example.com".
      setDomainsText(response.allowed_domains.join('\n'));
      void queryClient.invalidateQueries({ queryKey: ['widget-settings', botId] });
      void queryClient.invalidateQueries({ queryKey: ['widget-install', botId] });
    },
    onError: () => setSaved(false),
  });

  const upload = useMutation({
    mutationFn: (file: File) => api.uploadWidgetLogo(botId, file),
    onSuccess: (response) => {
      setLogoError(null);
      setForm((current) =>
        current
          ? { ...current, config: { ...current.config, logo_url: response.logo_url } }
          : current,
      );
      void queryClient.invalidateQueries({ queryKey: ['widget-settings', botId] });
    },
    onError: (error) => setLogoError(errorText(error)),
  });

  if (settings.isPending || !form) {
    return <p className="text-sm text-muted-foreground">Loading your settings...</p>;
  }
  if (settings.isError) {
    return <Alert variant="warning">Could not load the chatbot settings.</Alert>;
  }

  const config = form.config;
  const institute = settings.data?.institute_name ?? 'your institute';
  const defaultConsent = settings.data?.default_consent_text ?? '';
  const colourOk = isHex(config.primary_colour);

  function patchConfig(patch: Partial<typeof config>): void {
    setSaved(false);
    setForm((current) =>
      current ? { ...current, config: { ...current.config, ...patch } } : current,
    );
  }

  function setQuestion(index: number, value: string): void {
    const next = [...config.suggested_questions];
    next[index] = value;
    patchConfig({ suggested_questions: next });
  }

  function toggleField(field: LeadField): void {
    const has = config.lead_form.fields.includes(field);
    patchConfig({
      lead_form: {
        ...config.lead_form,
        fields: has
          ? config.lead_form.fields.filter((f) => f !== field)
          : [...config.lead_form.fields, field],
      },
    });
  }

  function onFile(file: File | undefined): void {
    if (!file) return;
    setLogoError(null);
    if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
      setLogoError('Please upload a PNG, JPG or WebP image.');
      return;
    }
    if (file.size > MAX_LOGO_BYTES) {
      setLogoError('The logo must be smaller than 500 KB.');
      return;
    }
    upload.mutate(file);
  }

  function submit(event: React.FormEvent): void {
    event.preventDefault();
    if (!form || !canEdit) return;
    setSaved(false);
    save.mutate({
      ...form,
      config: {
        ...config,
        suggested_questions: config.suggested_questions.map((q) => q.trim()).filter(Boolean),
      },
      allowed_domains: domainsText
        .split('\n')
        .map((line) => line.trim())
        .filter(Boolean),
    });
  }

  return (
    <form onSubmit={submit} className="space-y-6">
      {!canEdit && (
        <Alert>
          You can see these settings but not change them. Ask an owner or admin to make changes.
        </Alert>
      )}

      {/* --- appearance --------------------------------------------------- */}
      <Card>
        <CardHeader>
          <CardTitle>Appearance</CardTitle>
          <CardDescription>How the chat bubble and panel look on your website.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-1.5">
            <Label htmlFor="display-name">Name shown to visitors</Label>
            <Input
              id="display-name"
              value={config.display_name}
              placeholder={institute}
              maxLength={60}
              disabled={!canEdit}
              onChange={(e) => patchConfig({ display_name: e.target.value })}
            />
          </div>

          <div className="space-y-1.5">
            <Label>Logo</Label>
            <div className="flex items-center gap-3">
              <div className="flex h-14 w-14 items-center justify-center overflow-hidden rounded-lg border border-border bg-secondary">
                {config.logo_url ? (
                  <img
                    src={`${settings.data?.widget_origin ?? ''}${config.logo_url}`}
                    alt="Your logo"
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <span className="text-xs text-muted-foreground">None</span>
                )}
              </div>
              <div>
                <input
                  ref={fileInput}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="sr-only"
                  aria-label="Upload logo"
                  onChange={(e) => onFile(e.target.files?.[0])}
                />
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={!canEdit || upload.isPending}
                  onClick={() => fileInput.current?.click()}
                >
                  {upload.isPending ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Upload className="h-4 w-4" />
                  )}
                  <span className="ml-1">{config.logo_url ? 'Replace logo' : 'Upload logo'}</span>
                </Button>
                <p className="mt-1 text-xs text-muted-foreground">
                  PNG, JPG or WebP, up to 500 KB. We clean the file before using it.
                </p>
                {logoError && <p className="mt-1 text-xs text-destructive">{logoError}</p>}
              </div>
            </div>
          </div>

          <div className="grid gap-5 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor="colour">Main colour</Label>
              <div className="flex items-center gap-2">
                <input
                  id="colour-picker"
                  type="color"
                  aria-label="Pick a colour"
                  className="h-9 w-12 cursor-pointer rounded border border-border bg-background p-1"
                  value={
                    colourOk && config.primary_colour.length === 7
                      ? config.primary_colour
                      : '#1d4ed8'
                  }
                  disabled={!canEdit}
                  onChange={(e) => patchConfig({ primary_colour: e.target.value })}
                />
                <Input
                  id="colour"
                  value={config.primary_colour}
                  maxLength={7}
                  disabled={!canEdit}
                  aria-invalid={!colourOk}
                  className={cn('font-mono', !colourOk && 'border-destructive')}
                  onChange={(e) => patchConfig({ primary_colour: e.target.value })}
                />
              </div>
              <p className="text-xs text-muted-foreground">
                Light colours are fine - the text on top adjusts so it stays readable.
              </p>
              {!colourOk && <p className="text-xs text-destructive">Use a colour like #1d4ed8.</p>}
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="position">Position on the page</Label>
              <select
                id="position"
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={config.position}
                disabled={!canEdit}
                onChange={(e) =>
                  patchConfig({ position: e.target.value as typeof config.position })
                }
              >
                <option value="bottom-right">Bottom right</option>
                <option value="bottom-left">Bottom left</option>
              </select>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* --- answer strictness ------------------------------------------------ */}
      {settings.data && <StrictnessCard kbId={settings.data.kb_id} canEdit={canEdit} />}

      {/* --- about the institute -------------------------------------------- */}
      <Card>
        <CardHeader>
          <CardTitle>About your institute</CardTitle>
          <CardDescription>
            Used in two places: the default welcome message, and finding the right page
            when a student writes "the college" instead of your name.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-1.5">
            <Label htmlFor="institute-type">What kind of institute is this?</Label>
            <select
              id="institute-type"
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              value={config.institute_type}
              disabled={!canEdit}
              onChange={(e) =>
                patchConfig({
                  institute_type: e.target.value as WidgetConfigValues['institute_type'],
                })
              }
            >
              <option value="college">College</option>
              <option value="coaching">Coaching class</option>
              <option value="training">Training institute</option>
              <option value="school">School</option>
              <option value="other">Something else</option>
            </select>
            <p className="text-xs text-muted-foreground">
              A coaching class talks about batches; a college talks about semesters and
              departments. This picks the right words for the messages you have not written
              yourself.
            </p>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="institute-name">Name</Label>
            <Input
              id="institute-name"
              value={config.institute_name}
              maxLength={120}
              disabled={!canEdit}
              placeholder={settings.data?.institute_name ?? ''}
              onChange={(e) => patchConfig({ institute_name: e.target.value })}
            />
            <p className="text-xs text-muted-foreground">
              The name your own website uses. Usually the short form everybody actually says.
            </p>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="institute-aliases">Other names (optional)</Label>
            <textarea
              id="institute-aliases"
              className="min-h-[60px] w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              value={config.institute_aliases.join('\n')}
              disabled={!canEdit}
              placeholder={'Pune Institute of Computer Technology'}
              onChange={(e) =>
                patchConfig({
                  institute_aliases: e.target.value
                    .split('\n')
                    .map((line) => line.trim())
                    .filter(Boolean)
                    .slice(0, 5),
                })
              }
            />
            <p className="text-xs text-muted-foreground">
              One per line, up to five. The full legal name on your approval letter belongs
              here - formal pages use it, and students never do.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* --- what it says -------------------------------------------------- */}
      <Card>
        <CardHeader>
          <CardTitle>What it says</CardTitle>
          <CardDescription>The first thing a visitor sees when they open the chat.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-1.5">
            <Label htmlFor="welcome">Welcome message</Label>
            <textarea
              id="welcome"
              className="min-h-[72px] w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              value={config.welcome_message}
              maxLength={300}
              disabled={!canEdit}
              onChange={(e) => patchConfig({ welcome_message: e.target.value })}
            />
          </div>

          <fieldset className="space-y-2">
            <legend className="text-sm font-medium">
              Suggested questions{' '}
              <span className="font-normal text-muted-foreground">(up to 4)</span>
            </legend>
            {Array.from({ length: MAX_QUESTIONS }, (_, index) => (
              <Input
                key={index}
                aria-label={`Suggested question ${index + 1}`}
                value={config.suggested_questions[index] ?? ''}
                maxLength={120}
                disabled={!canEdit}
                placeholder={
                  [
                    'What are the fees?',
                    'Do you offer weekend batches?',
                    'What documents do I need?',
                    '',
                  ][index]
                }
                onChange={(e) => setQuestion(index, e.target.value)}
              />
            ))}
          </fieldset>
        </CardContent>
      </Card>

      {/* --- enquiries ------------------------------------------------------ */}
      <Card>
        <CardHeader>
          <CardTitle>Collecting enquiries</CardTitle>
          <CardDescription>
            A &ldquo;Talk to a counsellor&rdquo; form, so a visitor you could not answer becomes a
            lead you can call.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="h-4 w-4"
              checked={config.lead_form.enabled}
              disabled={!canEdit}
              onChange={(e) =>
                patchConfig({ lead_form: { ...config.lead_form, enabled: e.target.checked } })
              }
            />
            Show the enquiry form
          </label>

          {config.lead_form.enabled && (
            <>
              <fieldset className="space-y-1.5">
                <legend className="text-sm font-medium">Ask for</legend>
                <p className="text-xs text-muted-foreground">
                  Name and mobile number are always asked for - an enquiry you cannot call back is
                  not a lead.
                </p>
                {OPTIONAL_LEAD_FIELDS.map((field) => (
                  <label key={field.value} className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      className="h-4 w-4"
                      checked={config.lead_form.fields.includes(field.value)}
                      disabled={!canEdit}
                      onChange={() => toggleField(field.value)}
                    />
                    {field.label}
                  </label>
                ))}
              </fieldset>

              <div className="space-y-1.5">
                <Label htmlFor="consent">Consent wording</Label>
                <textarea
                  id="consent"
                  className="min-h-[64px] w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
                  value={config.lead_form.consent_text}
                  maxLength={400}
                  disabled={!canEdit}
                  placeholder={defaultConsent}
                  onChange={(e) =>
                    patchConfig({
                      lead_form: { ...config.lead_form, consent_text: e.target.value },
                    })
                  }
                />
                <p className="text-xs text-muted-foreground">
                  Shown next to a tick box the visitor must tick. We keep the exact wording each
                  person saw. Leave empty to use the default above.
                </p>
              </div>
            </>
          )}
        </CardContent>
      </Card>

      {/* --- where it may appear ----------------------------------------------- */}
      <Card>
        <CardHeader>
          <CardTitle>Where it can appear</CardTitle>
          <CardDescription>
            The chatbot only works on websites you list here. Anyone else who copies your snippet
            gets nothing.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <Label htmlFor="domains">Your website addresses (one per line)</Label>
          <textarea
            id="domains"
            className="min-h-[96px] w-full rounded-md border border-input bg-background px-3 py-2 font-mono text-sm"
            value={domainsText}
            disabled={!canEdit}
            placeholder={'www.yourinstitute.com\nyourinstitute.com'}
            onChange={(e) => {
              setSaved(false);
              setDomainsText(e.target.value);
            }}
          />
          <p className="text-xs text-muted-foreground">
            Add every address where your website opens, for example{' '}
            <span className="font-mono">www.yourinstitute.com</span>. Entering{' '}
            <span className="font-mono">yourinstitute.com</span> also covers the{' '}
            <span className="font-mono">www</span> version. To allow subdomains, add them
            explicitly, like <span className="font-mono">*.yourinstitute.com</span>.
          </p>
        </CardContent>
      </Card>

      {/* --- publishing ----------------------------------------------------------- */}
      <Card>
        <CardHeader>
          <CardTitle>Publish</CardTitle>
          <CardDescription>
            Draft chatbots can be tried in the Preview tab but do not appear on your website.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div role="radiogroup" aria-label="Status" className="flex gap-2">
            {(
              [
                ['draft', 'Draft'],
                ['live', 'Live'],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={form.status === value}
                disabled={!canEdit}
                onClick={() => {
                  setSaved(false);
                  setForm({ ...form, status: value });
                }}
                className={cn(
                  'rounded-md border px-4 py-2 text-sm font-medium',
                  form.status === value
                    ? value === 'live'
                      ? 'border-green-600 bg-green-50 text-green-800'
                      : 'border-primary bg-primary/5 text-primary'
                    : 'border-border text-muted-foreground hover:bg-secondary',
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </CardContent>
      </Card>

      {save.isError && <Alert variant="warning">{errorText(save.error)}</Alert>}
      {saved && <Alert>Saved. {form.status === 'live' ? 'Your chatbot is live.' : ''}</Alert>}

      <div className="flex justify-end">
        <Button type="submit" disabled={!canEdit || save.isPending || !colourOk}>
          {save.isPending && <Loader2 className="mr-1 h-4 w-4 animate-spin" />}
          Save settings
        </Button>
      </div>
    </form>
  );
}


/**
 * How sure the chatbot has to be before it answers at all.
 *
 * Calibrated per knowledge base from its own corpus, because a similarity
 * threshold is a property of (corpus, embedding model, how that institute
 * writes) and not of the product: the shipped 0.40 was measured on one demo
 * institute and refused a real enquiry on the first college site it met.
 *
 * The manual override is a SHIFT from the calibrated value rather than a fixed
 * number, so "Strict" means the same thing - stricter than this corpus needs -
 * on a corpus calibrated at 0.34 and one calibrated at 0.44.
 */
function StrictnessCard({ kbId, canEdit }: { kbId: string; canEdit: boolean }) {
  const queryClient = useQueryClient();
  const strictness = useQuery({
    queryKey: ['strictness', kbId],
    queryFn: () => api.strictness(kbId),
  });

  const choose = useMutation({
    mutationFn: (value: Strictness) => api.setStrictness(kbId, value),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['strictness', kbId] }),
  });

  const recalibrate = useMutation({
    mutationFn: () => api.recalibrate(kbId),
  });

  const current = strictness.data;
  const calibratedOn = current?.calibration?.calibrated_at
    ? new Date(current.calibration.calibrated_at).toLocaleDateString()
    : null;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Answer strictness</CardTitle>
        <CardDescription>
          How closely a question has to match your content before the chatbot tries to answer
          it.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm">
          {current?.strictness === 'auto' || !current?.strictness
            ? calibratedOn
              ? `Auto (calibrated on ${calibratedOn})`
              : 'Auto (not calibrated yet)'
            : `Manual: ${current.strictness}`}
        </p>

        <div role="radiogroup" aria-label="Answer strictness" className="flex flex-wrap gap-2">
          {(['auto', 'strict', 'balanced', 'lenient'] as Strictness[]).map((value) => (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={(current?.strictness ?? 'auto') === value}
              disabled={!canEdit || choose.isPending}
              onClick={() => choose.mutate(value)}
              className={cn(
                'rounded-md border px-4 py-2 text-sm font-medium capitalize',
                (current?.strictness ?? 'auto') === value
                  ? 'border-primary bg-primary/5 text-primary'
                  : 'border-border text-muted-foreground hover:bg-secondary',
              )}
            >
              {value}
            </button>
          ))}
        </div>

        {current && (
          <p className="text-xs text-muted-foreground">
            Answering above {current.gate_threshold.toFixed(2)} similarity; refusing below{' '}
            {current.hard_floor.toFixed(2)} without asking the model at all. In between, the
            model is asked and decides for itself - a wrongly refused enquiry costs far more
            than a needless question.
          </p>
        )}

        {current?.calibration?.bands_overlap && (
          <Alert variant="warning">
            Some real questions about your content score no better than unrelated ones. The
            chatbot will err towards answering. Adding more pages usually fixes this.
          </Alert>
        )}

        {canEdit && (
          <div className="flex items-center gap-3">
            <Button
              variant="outline"
              size="sm"
              disabled={recalibrate.isPending || recalibrate.isSuccess}
              onClick={() => recalibrate.mutate()}
            >
              {recalibrate.isPending && <Loader2 className="mr-1 h-4 w-4 animate-spin" />}
              Recalibrate
            </Button>
            {recalibrate.isSuccess && (
              <span className="text-xs text-muted-foreground">
                Measuring against your content now. This takes a minute.
              </span>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
