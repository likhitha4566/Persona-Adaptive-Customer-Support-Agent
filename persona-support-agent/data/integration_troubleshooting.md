# Third-Party Integration Troubleshooting

## Overview
This guide covers common issues when integrating our platform with external services including Zapier, Slack, Google Workspace, and custom webhooks.

## Zapier Integration

### Connection Fails During Setup
**Symptom:** "Could not connect to your account" during Zapier authentication

**Steps to fix:**
1. Ensure your account has API access enabled (requires Professional plan or above)
2. Generate a dedicated API key for Zapier at Settings > Developer > API Keys
3. In Zapier, disconnect and reconnect the app using the new key
4. If using SSO, generate a non-SSO API key specifically for Zapier

### Zap Triggers Not Firing
**Symptom:** Zap is set up but events are not triggering

**Checklist:**
- Verify the trigger event actually occurred in our system (check audit logs)
- Ensure your Zap is set to "On" (not paused)
- Check if your subscription includes the event type being triggered
- Webhook delivery logs are visible at Settings > Developer > Webhook Logs
- Look for delivery failures and re-trigger from that log view

## Slack Integration

### Bot Not Posting to Channel
**Symptom:** Slack notifications are configured but nothing appears in the channel

**Fix steps:**
1. Go to Settings > Integrations > Slack > Reconfigure
2. Verify the bot has been invited to the target channel: `/invite @YourAppBot`
3. Check if the Slack workspace admin has restricted bot permissions
4. Test the connection from Settings > Integrations > Slack > Send Test Message
5. Review Slack's own audit log at your-workspace.slack.com/admin

### Wrong Channel Receiving Notifications
**Fix:** Settings > Integrations > Slack > Notification Rules — update channel mapping

## Google Workspace Integration

### Google Drive Sync Not Working
**Symptom:** Files uploaded to our platform are not appearing in connected Google Drive

**Fix:**
1. Reauthorize Google Workspace: Settings > Integrations > Google > Disconnect > Reconnect
2. Ensure the connected Google account has write access to the target Drive folder
3. Shared Drive folders require explicit permission for the connected service account
4. Check that Google Drive API is not disabled in your Google Workspace admin console

### Google Calendar Events Missing
**Fix:**
1. Verify the calendar ID is correct (find it in Google Calendar > Settings > your calendar > Calendar ID)
2. Ensure you granted both read and write calendar permissions during setup
3. Re-sync from Settings > Integrations > Google Calendar > Force Sync

## Custom Webhook Integrations

### Webhooks Not Being Received
**Debugging checklist:**
1. Confirm your endpoint is publicly accessible (not localhost)
2. Test your endpoint accepts POST requests with JSON body
3. Response must return HTTP 200 within 5 seconds (we retry failed deliveries)
4. Check Webhook Delivery Log: Settings > Developer > Webhooks > View Logs
5. Retry failed deliveries manually from the log view

### Payload Signature Validation Failing
Verify your signature check implementation:
```python
import hmac, hashlib

def verify(body: bytes, secret: str, header_sig: str) -> bool:
    computed = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"sha256={computed}", header_sig)
```
- `body` must be the **raw** request body bytes, not parsed JSON
- `secret` is the Webhook Secret shown in your dashboard (not your API key)

## General Integration Tips

- **Sandbox environment:** Test all integrations in our sandbox before enabling in production. Sandbox URL: sandbox.example.com
- **IP whitelisting:** Our webhook sender IPs are: 203.0.113.10, 203.0.113.11, 203.0.113.12
- **Timeout handling:** All outbound webhooks time out after 10 seconds
- **Retry policy:** Failed webhooks are retried at 5 min, 30 min, 2 hrs, 24 hrs intervals
