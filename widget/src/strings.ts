/**
 * Every string a visitor can see, in one place.
 *
 * One file because the widget is read by prospective students and their parents
 * across India, and Hindi is a planned addition rather than a hypothetical one.
 * Scattering these through components is what makes that a rewrite instead of a
 * translation.
 *
 * The error messages matter more than the labels. A visitor who hits a rate
 * limit or a quota has done nothing wrong and should not be shown a status code
 * or the word "quota" - they should be told, in a sentence, what to do next.
 */

export const strings = {
  // --- launcher and panel ---------------------------------------------
  launcherOpen: 'Open chat',
  launcherClose: 'Close chat',
  panelTitle: 'Chat',
  newChat: 'New chat',
  newChatLabel: 'Start a new chat',

  // --- composer ----------------------------------------------------------
  inputPlaceholder: 'Ask about courses, fees or admissions…',
  send: 'Send',
  sendLabel: 'Send message',
  charactersRemaining: (remaining: number) => `${remaining} characters left`,

  // --- streaming stages. Plain words, not jargon. -------------------------
  stageSearching: 'Searching…',
  stageReading: 'Reading…',
  stageWriting: 'Writing…',

  // --- feedback ------------------------------------------------------------
  helpful: 'This was helpful',
  notHelpful: 'This was not helpful',
  feedbackThanks: 'Thank you for the feedback.',
  commentPlaceholder: 'What went wrong? (optional)',
  commentSubmit: 'Send feedback',
  commentSkip: 'Skip',

  // --- lead form -------------------------------------------------------------
  talkToCounsellor: 'Talk to a counsellor',
  leadIntro: 'Leave your details and the institute will get in touch.',
  leadName: 'Your name',
  leadPhone: 'Mobile number',
  leadEmail: 'Email (optional)',
  leadCourse: 'Course you are interested in (optional)',
  leadSubmit: 'Send my details',
  leadSuccess: 'Thank you. The institute will contact you shortly.',
  leadConsentRequired: 'Please tick the box so we may contact you.',
  leadPhoneInvalid: 'Enter a 10-digit mobile number starting with 6, 7, 8 or 9.',
  leadEmailInvalid: 'Enter a valid email address.',
  leadNameRequired: 'Please enter your name.',

  // --- shown after an answer the bot could not give --------------------------
  noInfoPrompt: 'A counsellor can help with this.',

  // --- failures. Each says what to do, not what broke. ------------------------
  errorGeneric: 'Something went wrong. Please try again.',
  errorOffline: 'You appear to be offline. Check your connection and try again.',
  errorRateLimited: 'You are sending messages very quickly. Please wait a moment.',
  errorQuota: 'The assistant is unavailable right now. Please contact the institute directly.',
  errorExpired: 'Your session has expired. Please reload the page.',
  errorTooLong: (max: number) => `Please keep your question under ${max} characters.`,

  // --- accessibility -----------------------------------------------------------
  messageFromBot: 'Assistant',
  messageFromYou: 'You',
  sourcesLabel: 'Sources',
  // A visitor checking a fee or a date needs the sentence around the number,
  // and a short snippet cuts through exactly that.
  showMore: 'Show more',
  showLess: 'Show less',
  closeLabel: 'Close',
} as const;

export type Strings = typeof strings;
