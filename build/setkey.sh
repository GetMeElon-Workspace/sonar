#!/bin/zsh
# Saves the Pulse API key to .env without showing it on screen or in shell history.
cd "$(dirname "$0")/.."
printf 'Paste your Pulse API key, then press Return (it stays hidden): '
read -rs K; echo
[ -z "$K" ] && { echo "Nothing pasted. Run this again."; exit 1; }
umask 077
{ [ -f .env ] && grep -v '^PULSE_API_KEY=' .env; print -r -- "PULSE_API_KEY=$K"; } > .env.new; mv .env.new .env
echo "Saved ${#K} characters to .env, readable only by you. The download starts on its own."
