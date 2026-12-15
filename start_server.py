import sys
import os
import json
import time
import subprocess
import socket
import importlib.util

# Ensure working directory is the script directory
app_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(app_dir)
sys.path.insert(0, app_dir)

# Explicitly load gemini_web2api.py to avoid colliding with the gemini_web2api package folder
spec = importlib.util.spec_from_file_location("gemini_web2api_core", os.path.join(app_dir, "gemini_web2api.py"))
gemini_web2api = importlib.util.module_from_spec(spec)
sys.modules["gemini_web2api_core"] = gemini_web2api
spec.loader.exec_module(gemini_web2api)

def kill_port_listener(port=8081):
    """Find and kill any existing process listening on port."""
    try:
        cmd = f"powershell -NoProfile -Command \"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess\""
        out = subprocess.check_output(cmd, shell=True, text=True).strip()
        if out:
            pids = set(out.split())
            for pid in pids:
                try:
                    pid_int = int(pid)
                    if pid_int != os.getpid():
                        print(f"[*] Stopping previous server process (PID {pid_int})...")
                        subprocess.run(f"taskkill /F /PID {pid_int}", shell=True, capture_output=True)
                except ValueError:
                    pass
            time.sleep(1)
    except Exception:
        pass

def check_cookie_status(cfg):
    """Test if cookie_file exists and is still valid with Gemini."""
    cookie_file = cfg.get("cookie_file")
    if not cookie_file:
        return "none", "Anonymous Mode active (No Google login required; zero 401 errors)"
    
    if not os.path.isabs(cookie_file):
        cookie_file = os.path.join(app_dir, cookie_file)

    if not os.path.exists(cookie_file):
        return "missing", f"Cookie file not found at: {cookie_file}"

    try:
        with open(cookie_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        cookie_str = data.get("cookie", "")
        if not cookie_str:
            return "empty", "Cookie file exists but contains no 'cookie' key"
    except Exception as e:
        return "invalid", f"Error reading cookie JSON: {e}"

    print("[*] Testing Google account session & cookie validity...")
    try:
        raw = gemini_web2api.gemini_stream_generate("Ping: reply 'OK'", model_id=1, think_mode=1)
        text = gemini_web2api.extract_response_text(raw)
        if text and text.strip():
            return "valid", "Session is VALID & ACTIVE! (Google signed-in)"
        return "warning", "Connected to Gemini, but response was empty."
    except Exception as e:
        err = str(e)
        if "401" in err or "403" in err or "unauthorized" in err.lower():
            return "expired", "EXPIRED (Google returned 401 Unauthorized)"
        return "error", f"Connection test failed: {err}"

def main():
    print("=" * 74)
    print("             GEMINI WEB2API SERVER LAUNCHER & DIAGNOSTICS")
    print("=" * 74)
    
    # 1. Clean port 8081
    kill_port_listener(8081)

    # 2. Load configuration
    cfg_path = os.path.join(app_dir, "config.json")
    if os.path.exists(cfg_path):
        gemini_web2api.load_config(cfg_path)

    # Refresh build label (gemini_bl) from gemini.google.com to prevent 405 errors
    print("[*] Checking latest Gemini web build label (BL)...")
    gemini_web2api.update_bl_if_needed()
    
    port = gemini_web2api.CONFIG.get("port", 8081)
    keys = gemini_web2api.CONFIG.get("api_keys") or []
    api_key = keys[0] if keys else "sk-gemini"

    # 3. Check Cookie Status
    status, msg = check_cookie_status(gemini_web2api.CONFIG)
    if status == "valid":
        print(f" [OK] Cookie Status: {msg}")
    elif status == "expired":
        print(f" [!] Cookie Status: {msg}")
        print("     -> Automatically falling back to Anonymous Mode (avoids 401 errors)")
        gemini_web2api.CONFIG["cookie_file"] = None
    elif status == "none":
        print(f" [i] Cookie Status: {msg}")
    else:
        print(f" [!] Cookie Status: {msg}")
        gemini_web2api.CONFIG["cookie_file"] = None

    print("-" * 74)
    print("  OPEN DESIGN, OPENCODE & APP CONFIGURATION:")
    print("-" * 74)
    print(f"  Protocol:      OpenAI API (or Custom Provider)")
    print(f"  Base URL:      http://127.0.0.1:{port}/v1")
    print(f"  API Key:       {api_key} (or any string)")
    print()
    print("  Models Available:")
    print("    * gemini-4-neon         - New Gemini 4 Neon (Balanced frontier reasoning & agentic coding)")
    print("    * gemini-4-carbon       - Google Frontier flagship (Deep reasoning & architecture)")
    print("    * gemini-4-hydrogen     - Frontier fast agentic model (High thinking, fast execution)")
    print("    * gemini-4-argon        - Frontier interactive coding (Argon with thinking)")
    print("    * gemini-3.8-flash      - Ultra-fast & lightweight (Instant response)")
    print("    * gemini-auto           - Auto model selection")
    print("    * gemini-2.5-pro / 2.0  - API compatibility aliases")
    print("    * claude-3-5-sonnet     - Claude alias (maps to Gemini 4)")
    print("    * gpt-4o                - OpenAI alias (maps to Gemini 4)")
    print("-" * 74)
    print(f"  Server listening on http://127.0.0.1:{port} (multi-threaded)")
    print("  Press Ctrl+C anytime to stop.")
    print("=" * 74)
    print()

    # 4. Start Multi-threaded HTTP Server
    try:
        from http.server import HTTPServer
        from socketserver import ThreadingMixIn

        class ThreadedServer(ThreadingMixIn, HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        server = ThreadedServer(("0.0.0.0", port), gemini_web2api.GeminiHandler)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Server stopped by user.")
    except Exception as e:
        print(f"\n[!] Server error: {e}")

if __name__ == "__main__":
    main()
