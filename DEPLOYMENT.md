# Hosting Your Mental Health Chatbot

Deploy your chatbot to get a **public URL** that anyone can access from anywhere.

---

## Option 1: Render (Recommended - Free Tier)

### Step 1: Push to GitHub

1. Create a GitHub account at https://github.com
2. Create a new repository (e.g., `mental-health-chatbot`)
3. **Upload only these files** (not the CSV data files):
   - `app.py`
   - `requirements.txt` and `requirements-lite.txt`
   - `Procfile`
   - `runtime.txt`
   - `templates/` folder (all HTML files)
   - `static/` folder (style.css, script.js)

### Step 2: Deploy on Render

1. Go to **https://render.com** and sign up (free)
2. Click **"New +"** → **"Web Service"**
3. Connect your GitHub repository
4. Configure:
   - **Name:** `mental-health-chatbot` (or any name)
   - **Region:** Choose closest to you
   - **Branch:** `main`
   - **Build Command:** `pip install -r requirements-lite.txt`  
     *(Use requirements.txt for full emotion detection - needs paid tier)*
   - **Start Command:** (leave empty - Procfile handles it)
   - **Instance Type:** Free

5. **Add Environment Variable:**
   - Click **"Advanced"**
   - Add: `LITE_MODE` = `1`  
   (This skips the heavy emotion model so it fits in free tier memory)

6. Click **"Create Web Service"**
7. Wait 5–10 minutes for the first deploy
8. Your live URL: `https://your-app-name.onrender.com`

---

## Option 2: Railway

1. Go to **https://railway.app** and sign up
2. Click **"New Project"** → **"Deploy from GitHub"**
3. Connect your repo and select it
4. Railway auto-detects the app
5. Add env var: `LITE_MODE` = `1` (for free tier)
6. Deploy → Get your URL: `https://your-app.up.railway.app`

---

## Option 3: PythonAnywhere

1. Go to **https://www.pythonanywhere.com** (free account)
2. Open **Files** and upload your project
3. Create a **Web App**:
   - Manual configuration
   - Python 3.11
   - Add path: `/home/username/mental-health-chatbot`
4. Set **WSGI file** to point to your app
5. Set env var: `LITE_MODE=1` in the Web app config
6. Reload the web app
7. URL: `https://username.pythonanywhere.com`

---

## Full-Featured Mode (With Emotion Detection)

For **emotion detection** (requires ~1.5GB RAM):

- Use **Railway** or **Render paid tier** ($7/month)
- **Do not** set `LITE_MODE` (or set it to `0`)

---

## Important Notes

| Mode | Memory | Emotion detection |
|------|--------|-------------------|
| LITE_MODE=1 | ~512MB | No (uses "neutral") |
| Full mode | ~1.5GB | Yes |

- **Free tier:** Use `LITE_MODE=1` for smaller memory use
- **Cold starts:** Free tier may sleep after inactivity; first load can take 30–60 seconds
- **HTTPS:** All these hosts provide HTTPS automatically

---

## Troubleshooting

**"Application failed to start"**
- Ensure `LITE_MODE=1` is set for free tier
- Check that all files are in the repo (templates, static)

**"Out of memory"**
- Set `LITE_MODE=1` if not already
- Or upgrade to a paid plan

**Slow first response**
- Free tier services spin down when idle; first request wakes them up
- Expect 30–60 seconds for the first load after inactivity
