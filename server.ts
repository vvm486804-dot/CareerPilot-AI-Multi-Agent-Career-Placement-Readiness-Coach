import 'dotenv/config';
import crypto from 'node:crypto';
import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'node:fs';
import multer from 'multer';
import path from 'node:path';
import { extractText } from 'unpdf';
import { createServer as createViteServer } from 'vite';
import {
  AGENT_METADATA,
  AiConfigurationError,
  getRoadmapGameStats,
  isAiConfigured,
  recordRoadmapQuestAttempt,
  runCareerRecommendationAgent,
  runChatOrchestrator,
  runOpportunityScoutAgent,
  runProfileAnalysisAgent,
  runResumeAnalysisAgent,
  runRoadmapAgent,
  runRoadmapQuestGameAgent,
  runSkillGapAgent,
  runWeeklyProgressSummaryAgent,
  safeJsonParse,
  startMockInterviewAgent,
  submitInterviewAnswerAgent,
} from './server/agents.ts';
import {
  computeExplainableReadiness,
  createNotification,
  triggerPostOnboardingAutomation,
  triggerRoleSelectionAutomation,
  triggerTaskProgressAutomation,
} from './server/automations.ts';
import {
  db,
  hashPassword,
  seedDemoAccount,
  signSessionToken,
  verifyPassword,
  verifySessionToken,
} from './server/db.ts';
import { normalizeLeetcodeProblems } from './server/leetcode.ts';

seedDemoAccount();

const app = express();
app.set('trust proxy', true);
app.use(express.json({ limit: '4mb' }));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (file.mimetype === 'application/pdf' || file.originalname.toLowerCase().endsWith('.pdf')) {
      cb(null, true);
    } else {
      cb(new Error('Only PDF files are supported for resume upload.'));
    }
  },
});

const COOKIE_NAME = 'cp_session';

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(';')) {
    const idx = part.indexOf('=');
    if (idx > 0) {
      const k = part.slice(0, idx).trim();
      const v = part.slice(idx + 1).trim();
      out[k] = decodeURIComponent(v);
    }
  }
  return out;
}

function setSessionCookie(res: Response, token: string): void {
  res.cookie(COOKIE_NAME, token, {
    httpOnly: true,
    secure: true,
    sameSite: 'none',
    partitioned: true,
    maxAge: 7 * 24 * 60 * 60 * 1000,
    path: '/',
  });
}

function clearSessionCookie(res: Response): void {
  res.clearCookie(COOKIE_NAME, {
    httpOnly: true,
    secure: true,
    sameSite: 'none',
    partitioned: true,
    path: '/',
  });
}

interface AuthedRequest extends Request {
  userId?: string;
}

function requireAuth(req: AuthedRequest, res: Response, next: NextFunction): void {
  const authHeader = req.headers.authorization;
  let token: string | undefined;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    token = authHeader.slice(7).trim();
  } else {
    const cookies = parseCookies(req.headers.cookie);
    token = cookies[COOKIE_NAME];
    // Verify Origin on cookie-authenticated state-changing requests
    if (token && ['POST', 'PUT', 'PATCH', 'DELETE'].includes(req.method)) {
      const origin = req.headers.origin;
      const host = req.headers['x-forwarded-host'] || req.headers.host;
      const hasCustomHeader = Boolean(req.headers['x-requested-with']);
      if (origin && host && !origin.includes(String(host)) && !hasCustomHeader) {
        res.status(403).json({ error: 'Invalid request origin' });
        return;
      }
    }
  }

  const userId = verifySessionToken(token);
  if (!userId) {
    res.status(401).json({ error: 'Authentication required' });
    return;
  }

  const userExists = db.prepare('SELECT id FROM users WHERE id = ?').get(userId);
  if (!userExists) {
    res.status(401).json({ error: 'User account not found' });
    return;
  }

  req.userId = userId;
  next();
}

function handleAgentError(res: Response, err: unknown): void {
  if (err instanceof AiConfigurationError) {
    res.status(503).json({ error: err.message, code: err.code });
    return;
  }
  const msg = err instanceof Error ? err.message : 'Unexpected server error';
  if (msg.includes('API_KEY_INVALID') || msg.includes('PERMISSION_DENIED')) {
    res.status(403).json({
      error: 'Gemini API key was rejected. Please verify GEMINI_API_KEY in Settings > Secrets.',
      code: 'AI_KEY_INVALID',
    });
    return;
  }
  if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) {
    res.status(429).json({
      error: 'AI quota temporarily exceeded. Please wait a moment and try again.',
      code: 'AI_RATE_LIMIT',
    });
    return;
  }
  if (
    msg.includes('503') ||
    msg.includes('UNAVAILABLE') ||
    msg.includes('high demand') ||
    msg.includes('overloaded')
  ) {
    res.status(503).json({
      error: 'The AI service is temporarily busy. Please try again in a few seconds.',
      code: 'AI_UNAVAILABLE',
    });
    return;
  }
  res.status(500).json({ error: msg });
}

// ============================================================
// HEALTH & CONFIG STATUS (NO SECRETS EXPOSED)
// ============================================================
app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    aiConfigured: isAiConfigured(),
    googleOAuthConfigured: Boolean(process.env.GOOGLE_CLIENT_ID),
  });
});

// ============================================================
// AUTHENTICATION ROUTES
// ============================================================
app.post('/api/auth/signup', (req, res) => {
  const { fullName, email, password } = req.body as {
    fullName?: string;
    email?: string;
    password?: string;
  };
  if (!fullName?.trim() || !email?.trim() || !password || password.length < 6) {
    res.status(400).json({ error: 'Full name, valid email, and password (min 6 characters) are required.' });
    return;
  }
  const normalizedEmail = email.trim().toLowerCase();
  const existing = db.prepare('SELECT id FROM users WHERE email = ?').get(normalizedEmail);
  if (existing) {
    res.status(409).json({ error: 'An account with this email already exists.' });
    return;
  }

  const userId = crypto.randomUUID();
  const now = new Date().toISOString();
  const passHash = hashPassword(password);

  const tx = db.transaction(() => {
    db.prepare(
      `INSERT INTO users (id, email, password_hash, full_name, is_demo, created_at, updated_at)
       VALUES (?, ?, ?, ?, 0, ?, ?)`
    ).run(userId, normalizedEmail, passHash, fullName.trim(), now, now);

    db.prepare(
      `INSERT INTO student_profiles (user_id, full_name, email, onboarding_completed, updated_at)
       VALUES (?, ?, ?, 0, ?)`
    ).run(userId, fullName.trim(), normalizedEmail, now);
  });
  tx();

  const token = signSessionToken(userId);
  setSessionCookie(res, token);
  res.status(201).json({
    token,
    user: { id: userId, email: normalizedEmail, fullName: fullName.trim(), isDemo: false },
    onboardingCompleted: false,
  });
});

app.post('/api/auth/login', (req, res) => {
  const { email, password } = req.body as { email?: string; password?: string };
  if (!email?.trim() || !password) {
    res.status(400).json({ error: 'Email and password are required.' });
    return;
  }
  const normalizedEmail = email.trim().toLowerCase();
  const user = db
    .prepare('SELECT id, email, password_hash, full_name, is_demo FROM users WHERE email = ?')
    .get(normalizedEmail) as
    | { id: string; email: string; password_hash: string; full_name: string; is_demo: number }
    | undefined;

  if (!user || !verifyPassword(password, user.password_hash)) {
    res.status(401).json({ error: 'Invalid email or password.' });
    return;
  }

  const profile = db
    .prepare('SELECT onboarding_completed FROM student_profiles WHERE user_id = ?')
    .get(user.id) as { onboarding_completed: number } | undefined;

  const token = signSessionToken(user.id);
  setSessionCookie(res, token);
  res.json({
    token,
    user: {
      id: user.id,
      email: user.email,
      fullName: user.full_name,
      isDemo: user.is_demo === 1,
    },
    onboardingCompleted: profile?.onboarding_completed === 1,
  });
});

app.post('/api/auth/demo', (_req, res) => {
  const user = db
    .prepare('SELECT id, email, full_name, is_demo FROM users WHERE email = ?')
    .get('demo@careerpilot.edu') as
    | { id: string; email: string; full_name: string; is_demo: number }
    | undefined;

  if (!user) {
    res.status(404).json({ error: 'Sample demonstration account unavailable.' });
    return;
  }

  const token = signSessionToken(user.id);
  setSessionCookie(res, token);
  res.json({
    token,
    user: {
      id: user.id,
      email: user.email,
      fullName: user.full_name,
      isDemo: true,
    },
    onboardingCompleted: true,
  });
});

app.post('/api/auth/forgot-password', (req, res) => {
  const { email } = req.body as { email?: string };
  if (!email?.trim()) {
    res.status(400).json({ error: 'Please provide your registered email address.' });
    return;
  }
  res.json({
    message:
      'If an account matches this email, password recovery instructions are handled via your configured authentication provider. In this preview build, you can also sign up with a new account or explore the Sample Demonstration Account.',
  });
});

app.post('/api/auth/logout', (_req, res) => {
  clearSessionCookie(res);
  res.json({ ok: true });
});

app.get('/api/auth/me', (req, res) => {
  const authHeader = req.headers.authorization;
  let token: string | undefined;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    token = authHeader.slice(7).trim();
  } else {
    const cookies = parseCookies(req.headers.cookie);
    token = cookies[COOKIE_NAME];
  }

  const userId = verifySessionToken(token);
  if (!userId) {
    res.json({
      authenticated: false,
      user: null,
      onboardingCompleted: false,
      selectedTargetRole: '',
      aiConfigured: isAiConfigured(),
    });
    return;
  }

  const user = db
    .prepare('SELECT id, email, full_name, is_demo FROM users WHERE id = ?')
    .get(userId) as { id: string; email: string; full_name: string; is_demo: number } | undefined;

  if (!user) {
    res.json({
      authenticated: false,
      user: null,
      onboardingCompleted: false,
      selectedTargetRole: '',
      aiConfigured: isAiConfigured(),
    });
    return;
  }

  const profile = db
    .prepare('SELECT onboarding_completed, selected_target_role FROM student_profiles WHERE user_id = ?')
    .get(userId) as { onboarding_completed: number; selected_target_role: string } | undefined;

  res.json({
    authenticated: true,
    user: {
      id: user.id,
      email: user.email,
      fullName: user.full_name,
      isDemo: user.is_demo === 1,
    },
    onboardingCompleted: profile?.onboarding_completed === 1,
    selectedTargetRole: profile?.selected_target_role || '',
    aiConfigured: isAiConfigured(),
  });
});

// ============================================================
// PROFILE & ONBOARDING ROUTES
// ============================================================
app.get('/api/profile', requireAuth, (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const profile = db.prepare('SELECT * FROM student_profiles WHERE user_id = ?').get(userId) as
    | Record<string, unknown>
    | undefined;
  const skills = db
    .prepare('SELECT * FROM student_skills WHERE user_id = ? ORDER BY category, name')
    .all(userId);
  const projects = db
    .prepare('SELECT * FROM student_projects WHERE user_id = ? ORDER BY created_at DESC')
    .all(userId);

  res.json({
    profile: profile
      ? {
          ...profile,
          nonTechSkills: safeJsonParse(profile.non_tech_skills_json as string, {}),
          careerPreferences: safeJsonParse(profile.career_preferences_json as string, {}),
          notificationPrefs: safeJsonParse(profile.notification_prefs_json as string, {}),
          privacyPrefs: safeJsonParse(profile.privacy_prefs_json as string, {}),
          profileAnalysis: safeJsonParse(profile.profile_analysis_json as string, null),
          onboardingCompleted: Number(profile.onboarding_completed) === 1,
        }
      : null,
    skills,
    projects,
  });
});

app.put('/api/profile', requireAuth, async (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const body = req.body as {
    fullName?: string;
    collegeName?: string;
    currentLocation?: string;
    educationalQualification?: string;
    degree?: string;
    branch?: string;
    currentYear?: string;
    graduationYear?: string;
    cgpa?: string;
    nonTechSkills?: Record<string, number>;
    careerPreferences?: Record<string, unknown>;
    notificationPrefs?: Record<string, boolean>;
    privacyPrefs?: Record<string, boolean>;
    selectedTargetRole?: string;
    skills?: Array<{ category: string; name: string; proficiency?: string }>;
    projects?: Array<{
      type?: string;
      title: string;
      description?: string;
      techStack?: string;
      link?: string;
      duration?: string;
    }>;
    completeOnboarding?: boolean;
  };

  const now = new Date().toISOString();
  const existing = db.prepare('SELECT * FROM student_profiles WHERE user_id = ?').get(userId) as
    | Record<string, unknown>
    | undefined;

  const tx = db.transaction(() => {
    if (body.fullName?.trim()) {
      db.prepare('UPDATE users SET full_name = ?, updated_at = ? WHERE id = ?').run(
        body.fullName.trim(),
        now,
        userId
      );
    }

    db.prepare(
      `UPDATE student_profiles SET
        full_name = COALESCE(?, full_name),
        college_name = COALESCE(?, college_name),
        current_location = COALESCE(?, current_location),
        educational_qualification = COALESCE(?, educational_qualification),
        degree = COALESCE(?, degree),
        branch = COALESCE(?, branch),
        current_year = COALESCE(?, current_year),
        graduation_year = COALESCE(?, graduation_year),
        cgpa = COALESCE(?, cgpa),
        non_tech_skills_json = COALESCE(?, non_tech_skills_json),
        career_preferences_json = COALESCE(?, career_preferences_json),
        notification_prefs_json = COALESCE(?, notification_prefs_json),
        privacy_prefs_json = COALESCE(?, privacy_prefs_json),
        selected_target_role = COALESCE(?, selected_target_role),
        onboarding_completed = CASE WHEN ? = 1 THEN 1 ELSE onboarding_completed END,
        updated_at = ?
      WHERE user_id = ?`
    ).run(
      body.fullName ?? null,
      body.collegeName ?? null,
      body.currentLocation ?? null,
      body.educationalQualification ?? null,
      body.degree ?? null,
      body.branch ?? null,
      body.currentYear ?? null,
      body.graduationYear ?? null,
      body.cgpa ?? null,
      body.nonTechSkills ? JSON.stringify(body.nonTechSkills) : null,
      body.careerPreferences ? JSON.stringify(body.careerPreferences) : null,
      body.notificationPrefs ? JSON.stringify(body.notificationPrefs) : null,
      body.privacyPrefs ? JSON.stringify(body.privacyPrefs) : null,
      body.selectedTargetRole ?? null,
      body.completeOnboarding ? 1 : 0,
      now,
      userId
    );

    if (Array.isArray(body.skills)) {
      db.prepare('DELETE FROM student_skills WHERE user_id = ?').run(userId);
      for (const s of body.skills) {
        if (!s.name?.trim()) continue;
        db.prepare(
          `INSERT INTO student_skills (id, user_id, category, name, proficiency, source, created_at)
           VALUES (?, ?, ?, ?, ?, 'profile-form', ?)`
        ).run(
          crypto.randomUUID(),
          userId,
          s.category || 'Other Technical Skills',
          s.name.trim(),
          s.proficiency || 'Intermediate',
          now
        );
      }
    }

    if (Array.isArray(body.projects)) {
      db.prepare('DELETE FROM student_projects WHERE user_id = ?').run(userId);
      for (const p of body.projects) {
        if (!p.title?.trim()) continue;
        db.prepare(
          `INSERT INTO student_projects (id, user_id, type, title, description, tech_stack, link, duration, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          crypto.randomUUID(),
          userId,
          p.type || 'project',
          p.title.trim(),
          p.description || '',
          p.techStack || '',
          p.link || '',
          p.duration || '',
          now
        );
      }
    }
  });
  tx();

  let automationResult: unknown = null;
  if (body.completeOnboarding && Number(existing?.onboarding_completed) === 0) {
    automationResult = await triggerPostOnboardingAutomation(userId);
  }

  res.json({ ok: true, automationResult });
});

// ============================================================
// DASHBOARD OVERVIEW
// ============================================================
app.get('/api/dashboard', requireAuth, (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const readiness = computeExplainableReadiness(userId);
  const profile = db.prepare('SELECT * FROM student_profiles WHERE user_id = ?').get(userId) as
    | Record<string, unknown>
    | undefined;
  const recommendations = db
    .prepare('SELECT * FROM career_recommendations WHERE user_id = ? AND is_rejected = 0 ORDER BY is_selected DESC, created_at DESC')
    .all(userId) as Array<Record<string, unknown>>;
  const skills = db
    .prepare('SELECT category, name, proficiency FROM student_skills WHERE user_id = ?')
    .all(userId);
  const latestGap = db
    .prepare('SELECT * FROM skill_gap_reports WHERE user_id = ? ORDER BY created_at DESC LIMIT 1')
    .get(userId) as Record<string, unknown> | undefined;
  const latestRoadmap = db
    .prepare('SELECT * FROM learning_roadmaps WHERE user_id = ? ORDER BY created_at DESC LIMIT 1')
    .get(userId) as Record<string, unknown> | undefined;
  const roadmapTasks = latestRoadmap
    ? db
        .prepare('SELECT * FROM roadmap_tasks WHERE roadmap_id = ? ORDER BY week_number')
        .all(latestRoadmap.id)
    : [];
  const recentLogs = db
    .prepare('SELECT * FROM agent_execution_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 8')
    .all(userId);
  const notifications = db
    .prepare('SELECT * FROM notifications WHERE user_id = ? ORDER BY created_at DESC LIMIT 12')
    .all(userId);

  res.json({
    readiness,
    selectedTargetRole: profile?.selected_target_role || '',
    profileAnalysis: safeJsonParse(profile?.profile_analysis_json as string, null),
    recommendations: recommendations.map((r) => ({
      ...r,
      matchingSkills: safeJsonParse(r.matching_skills_json as string, []),
      missingSkills: safeJsonParse(r.missing_skills_json as string, []),
      learningTopics: safeJsonParse(r.learning_topics_json as string, []),
      beginnerProjects: safeJsonParse(r.beginner_projects_json as string, []),
      isSelected: Number(r.is_selected) === 1,
    })),
    skills,
    latestGap: latestGap
      ? {
          ...latestGap,
          acquiredSkills: safeJsonParse(latestGap.acquired_skills_json as string, []),
          improvingSkills: safeJsonParse(latestGap.improving_skills_json as string, []),
          missingSkills: safeJsonParse(latestGap.missing_skills_json as string, []),
          priorityMatrix: safeJsonParse(latestGap.priority_matrix_json as string, []),
        }
      : null,
    roadmap: latestRoadmap || null,
    roadmapTasks: (roadmapTasks as Array<Record<string, unknown>>).map((t) => ({
      ...t,
      resources: safeJsonParse(t.resources_json as string, []),
      leetcodeProblems: normalizeLeetcodeProblems(
        safeJsonParse(t.leetcode_problems_json as string, []),
        String(t.topic || ''),
        String(latestRoadmap?.target_role || '')
      ),
      isCompleted: Number(t.is_completed) === 1,
    })),
    recentLogs,
    notifications,
    aiConfigured: isAiConfigured(),
  });
});

// ============================================================
// AGENT 1: PROFILE ANALYSIS
// ============================================================
app.post('/api/agents/profile-analysis', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const result = await runProfileAnalysisAgent(req.userId!);
    res.json({ profileAnalysis: result });
  } catch (err) {
    handleAgentError(res, err);
  }
});

// ============================================================
// AGENT 2: CAREER RECOMMENDATIONS
// ============================================================
app.get('/api/careers', requireAuth, (req: AuthedRequest, res) => {
  const rows = db
    .prepare('SELECT * FROM career_recommendations WHERE user_id = ? AND is_rejected = 0 ORDER BY is_selected DESC, created_at DESC')
    .all(req.userId!) as Array<Record<string, unknown>>;

  res.json({
    recommendations: rows.map((r) => ({
      ...r,
      matchingSkills: safeJsonParse(r.matching_skills_json as string, []),
      missingSkills: safeJsonParse(r.missing_skills_json as string, []),
      learningTopics: safeJsonParse(r.learning_topics_json as string, []),
      beginnerProjects: safeJsonParse(r.beginner_projects_json as string, []),
      isSelected: Number(r.is_selected) === 1,
    })),
  });
});

app.post('/api/agents/career-recommendations', requireAuth, async (req: AuthedRequest, res) => {
  try {
    await runCareerRecommendationAgent(req.userId!);
    const rows = db
      .prepare('SELECT * FROM career_recommendations WHERE user_id = ? AND is_rejected = 0 ORDER BY is_selected DESC, created_at DESC')
      .all(req.userId!) as Array<Record<string, unknown>>;
    res.json({
      recommendations: rows.map((r) => ({
        ...r,
        matchingSkills: safeJsonParse(r.matching_skills_json as string, []),
        missingSkills: safeJsonParse(r.missing_skills_json as string, []),
        learningTopics: safeJsonParse(r.learning_topics_json as string, []),
        beginnerProjects: safeJsonParse(r.beginner_projects_json as string, []),
        isSelected: Number(r.is_selected) === 1,
      })),
    });
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.post('/api/careers/select', requireAuth, async (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const { roleName } = req.body as { roleName?: string };
  if (!roleName?.trim()) {
    res.status(400).json({ error: 'Role name is required' });
    return;
  }
  const cleanRole = roleName.trim();

  const tx = db.transaction(() => {
    db.prepare('UPDATE student_profiles SET selected_target_role = ?, updated_at = ? WHERE user_id = ?').run(
      cleanRole,
      new Date().toISOString(),
      userId
    );
    db.prepare('UPDATE career_recommendations SET is_selected = CASE WHEN role_name = ? THEN 1 ELSE 0 END WHERE user_id = ?').run(
      cleanRole,
      userId
    );
  });
  tx();

  const automation = await triggerRoleSelectionAutomation(userId, cleanRole);
  res.json({ ok: true, selectedTargetRole: cleanRole, automation });
});

app.post('/api/careers/:id/dismiss', requireAuth, (req: AuthedRequest, res) => {
  db.prepare('UPDATE career_recommendations SET is_rejected = 1, is_selected = 0 WHERE id = ? AND user_id = ?').run(
    req.params.id,
    req.userId!
  );
  res.json({ ok: true });
});

// ============================================================
// AGENT 3: SKILL GAP ANALYSIS
// ============================================================
app.get('/api/skill-gaps', requireAuth, (req: AuthedRequest, res) => {
  const rows = db
    .prepare('SELECT * FROM skill_gap_reports WHERE user_id = ? ORDER BY created_at DESC LIMIT 5')
    .all(req.userId!) as Array<Record<string, unknown>>;

  res.json({
    reports: rows.map((r) => ({
      ...r,
      acquiredSkills: safeJsonParse(r.acquired_skills_json as string, []),
      improvingSkills: safeJsonParse(r.improving_skills_json as string, []),
      missingSkills: safeJsonParse(r.missing_skills_json as string, []),
      priorityMatrix: safeJsonParse(r.priority_matrix_json as string, []),
    })),
  });
});

app.post('/api/agents/skill-gap', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const { targetRole } = req.body as { targetRole?: string };
    const profile = db
      .prepare('SELECT selected_target_role FROM student_profiles WHERE user_id = ?')
      .get(req.userId!) as { selected_target_role?: string } | undefined;
    const role = targetRole?.trim() || profile?.selected_target_role || 'Data Analyst';
    const report = await runSkillGapAgent(req.userId!, role);
    res.json({ report });
  } catch (err) {
    handleAgentError(res, err);
  }
});

// ============================================================
// AGENT 4: LEARNING ROADMAP
// ============================================================
app.get('/api/roadmaps', requireAuth, (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const roadmap = db
    .prepare('SELECT * FROM learning_roadmaps WHERE user_id = ? ORDER BY created_at DESC LIMIT 1')
    .get(userId) as Record<string, unknown> | undefined;

  const tasks = roadmap
    ? (db
        .prepare('SELECT * FROM roadmap_tasks WHERE roadmap_id = ? ORDER BY week_number')
        .all(roadmap.id) as Array<Record<string, unknown>>)
    : [];

  const gameStats = getRoadmapGameStats(
    userId,
    tasks.map((t) => String(t.id))
  );

  res.json({
    roadmap: roadmap || null,
    tasks: tasks.map((t) => ({
      ...t,
      resources: safeJsonParse(t.resources_json as string, []),
      leetcodeProblems: normalizeLeetcodeProblems(
        safeJsonParse(t.leetcode_problems_json as string, []),
        String(t.topic || ''),
        String(roadmap?.target_role || '')
      ),
      isCompleted: Number(t.is_completed) === 1,
    })),
    gameStats,
  });
});

app.post('/api/agents/roadmap', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const userId = req.userId!;
    const { targetRole, durationDays, dailyHours, regenerateFromProgress } = req.body as {
      targetRole?: string;
      durationDays?: number;
      dailyHours?: number;
      regenerateFromProgress?: boolean;
    };

    const profile = db
      .prepare('SELECT selected_target_role, career_preferences_json FROM student_profiles WHERE user_id = ?')
      .get(userId) as { selected_target_role?: string; career_preferences_json?: string } | undefined;
    const prefs = safeJsonParse<{ availableHoursPerDay?: number }>(profile?.career_preferences_json, {});

    const role = targetRole?.trim() || profile?.selected_target_role || 'Data Analyst';
    const validDays: 30 | 60 | 90 = durationDays === 30 ? 30 : durationDays === 90 ? 90 : 60;
    const hours = Math.min(8, Math.max(0.5, Number(dailyHours) || Number(prefs.availableHoursPerDay) || 2));

    let completedTopics: string[] = [];
    if (regenerateFromProgress) {
      const done = db
        .prepare('SELECT topic FROM roadmap_tasks WHERE user_id = ? AND is_completed = 1')
        .all(userId) as Array<{ topic: string }>;
      completedTopics = done.map((d) => d.topic);
    }

    const result = await runRoadmapAgent(userId, role, validDays, hours, completedTopics);

    const roadmap = db.prepare('SELECT * FROM learning_roadmaps WHERE id = ?').get(result.roadmapId) as
      | Record<string, unknown>
      | undefined;
    const tasks = db
      .prepare('SELECT * FROM roadmap_tasks WHERE roadmap_id = ? ORDER BY week_number')
      .all(result.roadmapId) as Array<Record<string, unknown>>;
    const gameStats = getRoadmapGameStats(
      userId,
      tasks.map((t) => String(t.id))
    );

    res.json({
      roadmap,
      tasks: tasks.map((t) => ({
        ...t,
        resources: safeJsonParse(t.resources_json as string, []),
        leetcodeProblems: normalizeLeetcodeProblems(
          safeJsonParse(t.leetcode_problems_json as string, []),
          String(t.topic || ''),
          String(roadmap?.target_role || role)
        ),
        isCompleted: Number(t.is_completed) === 1,
      })),
      gameStats,
    });
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.post('/api/agents/roadmap/quest', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const userId = req.userId!;
    const { taskId, forceRefresh } = req.body as { taskId?: string; forceRefresh?: boolean };
    if (!taskId?.trim()) {
      res.status(400).json({ error: 'Roadmap module taskId is required.' });
      return;
    }

    const quest = await runRoadmapQuestGameAgent(userId, taskId.trim(), Boolean(forceRefresh));
    res.json({ quest });
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.post('/api/roadmap-tasks/:taskId/quest-complete', requireAuth, (req: AuthedRequest, res) => {
  try {
    const userId = req.userId!;
    const { score, totalQuestions, streakBest } = req.body as {
      score?: number;
      totalQuestions?: number;
      streakBest?: number;
    };

    const result = recordRoadmapQuestAttempt(
      userId,
      String(req.params.taskId),
      Number(score ?? 0),
      Number(totalQuestions ?? 4),
      Number(streakBest ?? 0)
    );

    if (result.taskNewlyCompleted) {
      triggerTaskProgressAutomation(userId, result.roadmapId);
    }

    const tasks = db
      .prepare('SELECT id FROM roadmap_tasks WHERE roadmap_id = ?')
      .all(result.roadmapId) as Array<{ id: string }>;
    const gameStats = getRoadmapGameStats(
      userId,
      tasks.map((t) => t.id)
    );

    res.json({ ...result, gameStats });
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.patch('/api/roadmap-tasks/:taskId', requireAuth, (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const { isCompleted, notes, githubUrl } = req.body as {
    isCompleted?: boolean;
    notes?: string;
    githubUrl?: string;
  };
  const task = db
    .prepare('SELECT * FROM roadmap_tasks WHERE id = ? AND user_id = ?')
    .get(req.params.taskId, userId) as Record<string, unknown> | undefined;

  if (!task) {
    res.status(404).json({ error: 'Task not found' });
    return;
  }

  let nextGithubUrl = String(task.github_url || '');
  let autoCompletedFromGithub = false;

  if (typeof githubUrl === 'string') {
    const trimmedUrl = githubUrl.trim();
    if (!trimmedUrl) {
      res.status(400).json({
        error: 'Please enter a valid GitHub project link (e.g. https://github.com/username/repo).',
      });
      return;
    }
    const normalizedUrl = /^https?:\/\//i.test(trimmedUrl) ? trimmedUrl : `https://${trimmedUrl}`;
    const isValidGithub = /^https?:\/\/(www\.)?github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(?:\/.*)?$/i.test(
      normalizedUrl
    );
    if (!isValidGithub) {
      res.status(400).json({
        error: 'Please enter a valid GitHub repository URL (e.g. https://github.com/username/project-name).',
      });
      return;
    }
    nextGithubUrl = normalizedUrl;
    autoCompletedFromGithub = true;
  }

  const nextCompleted = autoCompletedFromGithub
    ? 1
    : typeof isCompleted === 'boolean'
      ? isCompleted
        ? 1
        : 0
      : Number(task.is_completed);
  const nextNotes = typeof notes === 'string' ? notes : String(task.notes || '');
  const completedAt =
    nextCompleted === 1 ? String(task.completed_at || new Date().toISOString()) : null;

  db.prepare(
    'UPDATE roadmap_tasks SET is_completed = ?, notes = ?, github_url = ?, completed_at = ? WHERE id = ? AND user_id = ?'
  ).run(nextCompleted, nextNotes, nextGithubUrl, completedAt, req.params.taskId, userId);

  if (nextCompleted === 1 && Number(task.is_completed) !== 1) {
    triggerTaskProgressAutomation(userId, String(task.roadmap_id));
  }

  res.json({
    ok: true,
    isCompleted: nextCompleted === 1,
    github_url: nextGithubUrl,
    completed_at: completedAt,
  });
});

// ============================================================
// AGENT 5: RESUME ANALYZER (PDF UPLOAD + TEXT EXTRACTION)
// ============================================================
app.get('/api/resumes', requireAuth, (req: AuthedRequest, res) => {
  const rows = db
    .prepare('SELECT * FROM resume_reviews WHERE user_id = ? ORDER BY created_at DESC LIMIT 10')
    .all(req.userId!) as Array<Record<string, unknown>>;

  res.json({
    reviews: rows.map((r) => ({
      ...r,
      strengths: safeJsonParse(r.strengths_json as string, []),
      improvements: safeJsonParse(r.improvements_json as string, []),
      missingSections: safeJsonParse(r.missing_sections_json as string, []),
      bulletRewrites: safeJsonParse(r.bullet_rewrites_json as string, []),
      skillVerification: safeJsonParse(r.skill_verification_json as string, []),
      recommendedCompanies: safeJsonParse(r.recommended_companies_json as string, []),
    })),
  });
});

app.post('/api/agents/resume-analyze', requireAuth, upload.single('resumePdf'), async (req: AuthedRequest, res) => {
  try {
    const userId = req.userId!;
    const { targetRole, pastedText, careerInterests } = req.body as {
      targetRole?: string;
      pastedText?: string;
      careerInterests?: string;
    };

    const profile = db
      .prepare('SELECT selected_target_role FROM student_profiles WHERE user_id = ?')
      .get(userId) as { selected_target_role?: string } | undefined;
    const role = targetRole?.trim() || profile?.selected_target_role || 'Data Analyst';

    let fileName = 'Pasted_Resume.txt';
    let extractedText = (pastedText || '').trim();

    if (req.file) {
      fileName = req.file.originalname;
      const magic = req.file.buffer.subarray(0, 5).toString('ascii');
      if (!magic.startsWith('%PDF')) {
        res.status(400).json({ error: 'Uploaded file is not a valid PDF document.' });
        return;
      }
      const pdfData = await extractText(new Uint8Array(req.file.buffer), { mergePages: true });
      extractedText = (Array.isArray(pdfData.text) ? pdfData.text.join('\n') : String(pdfData.text || '')).trim();
    }

    if (!extractedText || extractedText.length < 40) {
      res.status(400).json({
        error:
          'Could not extract readable text from this PDF (it may be a scanned image). Please upload a text-based PDF or paste your resume text.',
      });
      return;
    }

    const review = await runResumeAnalysisAgent(
      userId,
      role,
      fileName,
      extractedText,
      careerInterests?.trim() || ''
    );
    res.json({ review });
  } catch (err) {
    handleAgentError(res, err);
  }
});

// ============================================================
// AGENT 6: MOCK INTERVIEW SIMULATOR
// ============================================================
app.get('/api/interviews', requireAuth, (req: AuthedRequest, res) => {
  const sessions = db
    .prepare('SELECT * FROM interview_sessions WHERE user_id = ? ORDER BY created_at DESC LIMIT 15')
    .all(req.userId!) as Array<Record<string, unknown>>;

  const fullSessions = sessions.map((s) => {
    const questions = db
      .prepare('SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_number')
      .all(s.id) as Array<Record<string, unknown>>;
    const feedback = db
      .prepare('SELECT * FROM interview_feedback WHERE session_id = ? ORDER BY created_at')
      .all(s.id) as Array<Record<string, unknown>>;

    return {
      ...s,
      finalReport: safeJsonParse(s.final_report_json as string, null),
      questions: questions.map((q) => ({
        ...q,
        feedback: feedback.find((f) => f.question_id === q.id) || null,
      })),
    };
  });

  res.json({ sessions: fullSessions });
});

app.post('/api/agents/interview/start', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const { targetRole, preferredCompany, interviewType, difficulty, totalQuestions } = req.body as {
      targetRole?: string;
      preferredCompany?: string;
      interviewType?: 'Technical' | 'HR';
      difficulty?: 'Beginner' | 'Intermediate' | 'Advanced';
      totalQuestions?: number;
    };

    const role = targetRole?.trim() || 'Data Analyst';
    const company = preferredCompany?.trim() || '';
    const type = interviewType === 'HR' ? 'HR' : 'Technical';
    const diff = difficulty === 'Beginner' || difficulty === 'Advanced' ? difficulty : 'Intermediate';
    const count = Math.min(25, Math.max(15, Number(totalQuestions) || 15));

    const result = await startMockInterviewAgent(req.userId!, role, type, diff, count, company);
    res.json(result);
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.post('/api/agents/interview/answer', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const { sessionId, questionId, answer } = req.body as {
      sessionId?: string;
      questionId?: string;
      answer?: string;
    };
    if (!sessionId || !questionId || !answer?.trim()) {
      res.status(400).json({ error: 'Session, question ID, and answer text are required.' });
      return;
    }

    const result = await submitInterviewAnswerAgent(req.userId!, sessionId, questionId, answer.trim());
    res.json(result);
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.post('/api/interviews/:id/terminate', requireAuth, (req: AuthedRequest, res) => {
  const { id } = req.params;
  const session = db
    .prepare('SELECT id FROM interview_sessions WHERE id = ? AND user_id = ?')
    .get(id, req.userId!) as { id: string } | undefined;

  if (!session) {
    res.status(404).json({ error: 'Interview session not found.' });
    return;
  }

  db.prepare(
    `UPDATE interview_sessions SET status = 'terminated', completed_at = ? WHERE id = ? AND user_id = ?`
  ).run(new Date().toISOString(), id, req.userId!);

  res.json({ ok: true, status: 'terminated' });
});

// ============================================================
// AGENT 7: INTERNSHIP & OPPORTUNITY SCOUT
// ============================================================
app.get('/api/opportunities', requireAuth, (req: AuthedRequest, res) => {
  const rows = db
    .prepare('SELECT * FROM internship_opportunities WHERE user_id = ? ORDER BY created_at DESC')
    .all(req.userId!) as Array<Record<string, unknown>>;

  res.json({
    opportunities: rows.map((o) => ({
      ...o,
      eligibility: safeJsonParse(o.eligibility_json as string, []),
      isVerifiedResource: Number(o.is_verified_resource) === 1,
    })),
    notice:
      'Live employer ATS scraping is disabled in this environment to prevent fabricated listings. Below are verified official portals tailored to your profile — always confirm live eligibility and closing dates on the source site.',
  });
});

app.post('/api/agents/opportunities', requireAuth, async (req: AuthedRequest, res) => {
  try {
    await runOpportunityScoutAgent(req.userId!);
    const rows = db
      .prepare('SELECT * FROM internship_opportunities WHERE user_id = ? ORDER BY created_at DESC')
      .all(req.userId!) as Array<Record<string, unknown>>;
    res.json({
      opportunities: rows.map((o) => ({
        ...o,
        eligibility: safeJsonParse(o.eligibility_json as string, []),
        isVerifiedResource: Number(o.is_verified_resource) === 1,
      })),
    });
  } catch (err) {
    handleAgentError(res, err);
  }
});

// ============================================================
// CENTRAL AI CHATBOT & ORCHESTRATOR
// ============================================================
app.get('/api/chat', requireAuth, (req: AuthedRequest, res) => {
  const rows = db
    .prepare('SELECT * FROM chat_history WHERE user_id = ? ORDER BY created_at ASC LIMIT 60')
    .all(req.userId!) as Array<Record<string, unknown>>;

  res.json({
    messages: rows.map((m) => ({
      id: m.id,
      role: m.role,
      content: m.content,
      agentsUsed: safeJsonParse(m.agents_used_json as string, []),
      createdAt: m.created_at,
    })),
  });
});

app.post('/api/chat', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const { message } = req.body as { message?: string };
    if (!message?.trim()) {
      res.status(400).json({ error: 'Message cannot be empty.' });
      return;
    }
    const result = await runChatOrchestrator(req.userId!, message.trim());
    res.json(result);
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.delete('/api/chat', requireAuth, (req: AuthedRequest, res) => {
  db.prepare('DELETE FROM chat_history WHERE user_id = ?').run(req.userId!);
  res.json({ ok: true });
});

// ============================================================
// PROGRESS TRACKER & AGENT ACTIVITY CENTRE
// ============================================================
app.get('/api/progress', requireAuth, (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const readiness = computeExplainableReadiness(userId);
  const tasks = db
    .prepare('SELECT week_number, topic, task_title, is_completed, completed_at, estimated_hours FROM roadmap_tasks WHERE user_id = ? ORDER BY week_number')
    .all(userId) as Array<Record<string, unknown>>;
  const projects = db.prepare('SELECT id, title, type, created_at FROM student_projects WHERE user_id = ?').all(userId);
  const resumes = db.prepare('SELECT id, file_name, target_role, created_at FROM resume_reviews WHERE user_id = ? ORDER BY created_at DESC').all(userId);
  const interviews = db
    .prepare('SELECT id, target_role, interview_type, difficulty, status, final_report_json, created_at FROM interview_sessions WHERE user_id = ? ORDER BY created_at DESC')
    .all(userId) as Array<Record<string, unknown>>;

  res.json({
    readiness,
    tasks: tasks.map((t) => ({ ...t, isCompleted: Number(t.is_completed) === 1 })),
    projects,
    resumes,
    interviews: interviews.map((i) => ({
      ...i,
      finalReport: safeJsonParse(i.final_report_json as string, null),
    })),
  });
});

app.post('/api/agents/weekly-summary', requireAuth, async (req: AuthedRequest, res) => {
  try {
    const summary = await runWeeklyProgressSummaryAgent(req.userId!);
    res.json({ summary });
  } catch (err) {
    handleAgentError(res, err);
  }
});

app.get('/api/agent-logs', requireAuth, (req: AuthedRequest, res) => {
  const logs = db
    .prepare('SELECT * FROM agent_execution_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 60')
    .all(req.userId!);
  res.json({
    agents: AGENT_METADATA,
    logs,
  });
});

// ============================================================
// NOTIFICATIONS & ACCOUNT MANAGEMENT
// ============================================================
app.patch('/api/notifications/:id/read', requireAuth, (req: AuthedRequest, res) => {
  db.prepare('UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?').run(
    req.params.id,
    req.userId!
  );
  res.json({ ok: true });
});

app.post('/api/notifications/read-all', requireAuth, (req: AuthedRequest, res) => {
  db.prepare('UPDATE notifications SET is_read = 1 WHERE user_id = ?').run(req.userId!);
  res.json({ ok: true });
});

app.delete('/api/account', requireAuth, (req: AuthedRequest, res) => {
  const userId = req.userId!;
  const user = db.prepare('SELECT is_demo FROM users WHERE id = ?').get(userId) as
    | { is_demo: number }
    | undefined;
  if (user?.is_demo === 1) {
    res.status(400).json({ error: 'The shared Sample Demonstration Account cannot be deleted.' });
    return;
  }
  db.prepare('DELETE FROM users WHERE id = ?').run(userId);
  clearSessionCookie(res);
  res.json({ ok: true });
});

app.get('/careerpilot-ai-source.zip', (_req, res) => {
  const zipPath = path.resolve(process.cwd(), 'public', 'careerpilot-ai-source.zip');
  if (!fs.existsSync(zipPath)) {
    res.status(404).json({ error: 'Source archive not found.' });
    return;
  }
  res.setHeader('Content-Type', 'application/zip');
  res.setHeader('Content-Disposition', 'attachment; filename="careerpilot-ai-source.zip"');
  res.sendFile(zipPath);
});

// Multer error handler
app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
  if (err instanceof multer.MulterError || (err instanceof Error && err.message.includes('PDF'))) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid upload' });
    return;
  }
  next(err);
});

const PORT = Number(process.env.PORT) || 3000;
const isProd = process.env.NODE_ENV === 'production';

async function startServer() {
  if (!isProd && fs.existsSync(path.resolve(process.cwd(), 'vite.config.ts'))) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`CareerPilot AI server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
