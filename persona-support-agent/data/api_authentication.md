# API Authentication Guide

## Overview
Our REST API uses Bearer Token authentication. Every request must include a valid token in the Authorization header.

## Header Format
```
Authorization: Bearer <your_api_token>
```

## Common Error Codes

### 401 Unauthorized
- Token is missing from the request header
- Token has expired (tokens expire after 24 hours)
- Token was revoked manually from the dashboard
- Token format is incorrect (missing "Bearer " prefix)

**Fix:** Regenerate your API key from Settings > API Keys > Create New Key

### 403 Forbidden
- Your subscription plan does not include API access
- The endpoint you're calling requires elevated permissions
- Your account has been rate-limited due to excessive requests

**Fix:** Upgrade your plan or contact support for permission adjustment

### 429 Too Many Requests
- You have exceeded 1000 requests per hour (Standard Plan)
- Enterprise plan allows 10,000 requests per hour

**Fix:** Implement exponential backoff or upgrade your plan

## Token Generation Steps
1. Log in to your dashboard at app.example.com
2. Navigate to Settings > Developer > API Keys
3. Click "Generate New Key"
4. Copy the token immediately — it is only shown once
5. Store it securely in environment variables, never in code

## Testing Your Token
```bash
curl -H "Authorization: Bearer YOUR_TOKEN" https://api.example.com/v1/ping
```
Expected response: `{"status": "ok", "authenticated": true}`

## Security Best Practices
- Never commit API keys to version control (GitHub, GitLab)
- Rotate keys every 90 days
- Use separate keys for development and production environments
- Set IP restrictions on production keys from the dashboard
