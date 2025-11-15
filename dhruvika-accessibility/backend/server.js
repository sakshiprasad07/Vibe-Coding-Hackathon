// server.js
require('dotenv').config();
const express = require('express');
const multer = require('multer');
const cors = require('cors');
const axios = require('axios');
const FormData = require('form-data');

const upload = multer();
const app = express();
app.use(cors());
app.use(express.json({ limit: '1mb' }));

const OPENAI_KEY = process.env.OPENAI_API_KEY || null;
const PORT = process.env.PORT || 4000;

/* ---------- Helpers ---------- */
const callOpenAIChat = async (prompt, system = '') => {
  if (!OPENAI_KEY) throw new Error('no-key');
  const body = {
    model: 'gpt-4o-mini', // change if your account doesn't support this
    messages: []
  };
  if (system) body.messages.push({ role: 'system', content: system });
  body.messages.push({ role: 'user', content: prompt });

  const res = await axios.post('https://api.openai.com/v1/chat/completions', body, {
    headers: { Authorization: `Bearer ${OPENAI_KEY}` }
  });
  return res.data.choices?.[0]?.message?.content || '';
};

/* ---------- /simplify ---------- */
/* ---------- /simplify (improved fallback if no AI key) ---------- */
app.post('/simplify', async (req, res) => {
  const text = (req.body?.text || '').trim();
  if (!text) return res.status(400).json({ error: 'No text provided' });

  // If OpenAI key exists, keep original AI flow
  if (OPENAI_KEY) {
    try {
      const prompt = `Simplify the following text for a college student. Make it short, clear, and use simple words:\n\n${text}`;
      const simplified = await callOpenAIChat(prompt);
      return res.json({ simplified: simplified.trim() });
    } catch (err) {
      console.error('simplify (AI) err', err.message || err);
      // fall through to local fallback
    }
  }

  // Local fallback simplifier (rule-based)
  try {
    // 1) Shorten long text: keep first 2 sentences and max 120 chars
    const sentences = (text.match(/[^.!?]+[.!?]?/g) || []).map(s => s.trim());
    let out = sentences.slice(0, 2).join(' ');
    if (!out) out = text.slice(0, 120);

    // 2) Replace some common complex words with simpler alternatives
    const replacements = {
      'utilize': 'use',
      'approximately': 'about',
      'demonstrate': 'show',
      'implement': 'build',
      'commence': 'start',
      'endeavor': 'try',
      'subsequent': 'next',
      'facilitate': 'help',
      'individuals': 'people',
      'obtain': 'get',
      'prior to': 'before'
    };
    out = out.replace(new RegExp('\\b(' + Object.keys(replacements).join('|') + ')\\b', 'gi'),
      (m) => replacements[m.toLowerCase()] || m);

    // 3) Make sentences shorter (split clauses)
    out = out.replace(/, but /gi, '. ').replace(/, which /gi, '. ').replace(/; /g, '. ');

    // 4) Ensure short result
    if (out.length > 220) out = out.slice(0, 220) + '...';

    return res.json({ simplified: out });
  } catch (err) {
    console.error('simplify fallback err', err);
    // ultimate fallback: return a truncated version
    return res.json({ simplified: text.slice(0, 200) + (text.length > 200 ? '...' : '') });
  }
});


/* ---------- /summarize ---------- */
app.post('/summarize', async (req, res) => {
  const text = (req.body?.text || '').trim();
  if (!text) return res.status(400).json({ error: 'No text provided' });

  if (!OPENAI_KEY) {
    const summary = text.split(/\s+/).slice(0, 40).join(' ') + (text.split(/\s+/).length > 40 ? '...' : '');
    return res.json({ summary });
  }

  try {
    const prompt = `Summarize the following text in 2-3 short bullet points:\n\n${text}`;
    const summary = await callOpenAIChat(prompt);
    res.json({ summary: summary.trim() });
  } catch (err) {
    console.error('summarize err', err.message || err);
    const summary = text.split(/\s+/).slice(0, 40).join(' ') + (text.split(/\s+/).length > 40 ? '...' : '');
    res.json({ summary });
  }
});

/* ---------- /tts (text -> audio) ----------
  - Tries to call OpenAI TTS-like endpoint if available.
  - If not available or no key: returns 204 so frontend falls back to browser TTS.
  NOTE: OpenAI TTS endpoints and params may differ by account. Replace with ElevenLabs/AWS Polly if you prefer.
*/
app.post('/tts', async (req, res) => {
  const text = (req.body?.text || '').trim();
  if (!text) return res.status(400).json({ error: 'No text' });

  if (!OPENAI_KEY) {
    // no server TTS available
    return res.status(204).send();
  }

  try {
    // This is a *generic* attempt for OpenAI-like TTS endpoint.
    // If your account doesn't support it, this will throw and fallback to 500.
    const ttsBody = { input: text, voice: 'alloy' }; // provider-specific
    const ttsResp = await axios.post('https://api.openai.com/v1/audio/speech', ttsBody, {
      responseType: 'arraybuffer',
      headers: {
        Authorization: `Bearer ${OPENAI_KEY}`,
        'Content-Type': 'application/json'
      }
    });

    res.set('Content-Type', 'audio/mpeg');
    res.send(Buffer.from(ttsResp.data));
  } catch (err) {
    console.warn('TTS failed or not available for this key:', err.response?.data || err.message || err);
    // Let frontend use browser TTS
    res.status(204).send();
  }
});

/* ---------- /stt (audio upload) ----------
  Accepts multipart form-data 'file' field. Tries OpenAI transcription (whisper) if key exists.
  Fallback: returns 204 (frontend will handle lack of server STT).
*/
app.post('/stt', upload.single('file'), async (req, res) => {
  if (!req.file) return res.status(400).send('no file uploaded');
  if (!OPENAI_KEY) return res.status(204).send();

  try {
    // Use form-data to call OpenAI audio transcriptions endpoint
    const form = new FormData();
    form.append('file', req.file.buffer, 'recording.webm');
    form.append('model', 'whisper-1'); // change if needed

    const resp = await axios.post('https://api.openai.com/v1/audio/transcriptions', form, {
      headers: {
        Authorization: `Bearer ${OPENAI_KEY}`,
        ...form.getHeaders()
      }
    });

    const text = resp.data?.text || '';
    res.send(text);
  } catch (err) {
    console.error('stt err', err.response?.data || err.message || err);
    res.status(500).send('(stt failed)');
  }
});

/* ---------- Health ---------- */
app.get('/', (req, res) => res.send({ status: 'AE backend ok' }));

app.listen(PORT, () => {
  console.log(`AE backend running on ${PORT}`);
  if (!OPENAI_KEY) console.log('Warning: OPENAI_API_KEY not set — server will use fallbacks.');
});
