# Deployment

| Part | Host | URL |
|---|---|---|
| Backend (FastAPI, Docker) | Render (free web service, `render.yaml`) | `https://voicemarkers-api.onrender.com` |
| Frontend (static Vite build) | Vercel (free, project `voice-markers`) | `https://voice-markers.vercel.app` |

Why these hosts: both are free and deploy straight from GitHub. Render's free plan has
512 MB of RAM. The backend (scikit-learn, SHAP with numba, Praat) peaks at about 356 MB
while analysing a browser recording, measured locally. It used to peak at about 576 MB,
because `librosa.resample` loads about 190 MB of extra modules on first use. Resampling
now calls `soxr` directly with librosa's own default settings, which gives bit-identical
audio. The trade-off: the free service sleeps after about 15 minutes without traffic.
The frontend is plain static files, which any static host serves well.

## How deploys happen

Both hosts deploy from GitHub; neither needs a token or a GitHub secret:

1. **On every push and pull request:** `.github/workflows/ci.yml` runs Python lint and
   tests, frontend checks, and a **Docker smoke test**. The smoke test builds the
   production image, starts it, checks `/health`, sends the sample WAV and a WebM file to
   `/predict/audio`, and checks that the container runs as a non-root user.
2. **Backend:** Render builds `backend/Dockerfile` and deploys each push to `main`
   **after the GitHub checks pass** (`autoDeployTrigger: checksPass` in `render.yaml`).
   It switches traffic only when the new build answers `/health`.
3. **Frontend:** Vercel's GitHub integration builds `frontend/` and deploys every push to
   `main` to production (and every other branch or PR to a preview URL). The API address is
   the Vercel project variable `VITE_API_BASE_URL`, set to the Render URL.

## One-time setup

### 1. Render (backend)

1. Sign in at <https://dashboard.render.com> with GitHub and give Render access to this
   repository.
2. **New → Blueprint**, pick this repository and apply `render.yaml`. It creates the
   `voicemarkers-api` web service (Docker, free plan, Singapore region) with these
   variables:

| Variable | Value | Purpose |
|---|---|---|
| `CORS_ORIGINS` | `https://voice-markers.vercel.app` | the only website allowed to call the API from a browser |
| `CLIENT_IP_HEADER` | `CF-Connecting-IP` | Render sits behind Cloudflare, which sets this header to the visitor's IP; the rate limiter counts per this IP |
| `FORWARDED_HOPS` | `0` | `X-Forwarded-For` isn't used: on Render its last entry is a proxy address that changes per request |
| `APP_ENV` | `production` | |

Render sets `PORT` and `RENDER_GIT_COMMIT` itself; `/health` reports the commit as `build`.
If Render gives the service a different URL than `voicemarkers-api.onrender.com` (the
name was taken), use that URL in the steps below.

### 2. Vercel (frontend)

The Vercel project `voice-markers` is connected to this GitHub repository:

- **Root Directory** `frontend`, framework **Vite**. Build settings come from
  `frontend/vercel.json`, which also sets the security headers.
- **Environment variable** `VITE_API_BASE_URL` = `https://voicemarkers-api.onrender.com`
  for Production, Preview and Development. Vite bakes it into the JavaScript bundle at
  build time, so after changing it, redeploy.
- **Production URL:** `https://voice-markers.vercel.app`. To use a different domain, change
  `CORS_ORIGINS` in `render.yaml` (or in the Render dashboard) to match.
- Preview deployments are protected by Vercel Authentication (the project default).
  The production domain is public.

### 3. First deploy

After the Blueprint's first build, check that:

- `https://voicemarkers-api.onrender.com/health` shows `"model_loaded": true` and the
  commit as `build`;
- the Vercel URL loads, and "Try a sample" returns a result;
- recording works in a real browser with a real microphone. CI can't test this.

## Configuration reference (backend environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `7860` in the image (Render sets its own) | Port uvicorn listens on |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed browser origins |
| `MAX_UPLOAD_MB` | `5` | Upload size limit |
| `RATE_LIMIT_PER_MINUTE` | `10` | Prediction requests per client per minute (0 = off) |
| `FORWARDED_HOPS` | `0` | Trusted proxies in front of the app (counted from the right of `X-Forwarded-For`) |
| `CLIENT_IP_HEADER` | empty | Header the proxy sets to the client IP; takes precedence when present |
| `MODEL_PATH` | `backend/models/` | Directory with `model.joblib` and `model_metadata.json` |
| `BUILD_SHA` | `RENDER_GIT_COMMIT`, else `dev` | Build identifier shown by `/health` |

## Rolling back

- **Backend:** in Render, open the service's **Events**, choose an earlier deploy and
  **Rollback**.
- **Frontend:** in Vercel, open **Deployments**, choose an earlier production deployment,
  then **Promote to Production**. Or run `vercel rollback`.

## Alternative: Hugging Face Spaces

`deploy/deploy_space.py` and `deploy/wait_for_space.py` can still upload the backend to a
Docker Space (16 GB free, sleeps after about 48 hours idle). They are no longer run by
CI. Usage is in each script's docstring.

## Things to know

- **Cold start:** the free Render service sleeps after about 15 minutes without traffic.
  The first request after that waits while it starts, which can take up to a minute. The
  frontend says so if analysing takes longer than 8 seconds.
- **Memory headroom:** about 150 MB below the 512 MB limit. A dependency that loads a
  large library at request time could push it over; Render then restarts the service.
- **Rate limits are per process:** if the service ever runs more than one worker, each
  counts separately.
- **Privacy:** Render's logs show request lines (method, path, status) but never audio
  bodies. The app doesn't log request content.
