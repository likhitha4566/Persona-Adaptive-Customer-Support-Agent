# Team Management and Permissions Guide

## Overview
This guide explains how to manage team members, roles, and permissions in your account.

## User Roles

### Admin
Full access to everything including:
- Add, remove, and manage all team members
- Access and modify billing settings
- View all audit logs
- Configure SSO and security settings
- Manage API keys for the organization
- Delete the account

**Rule:** Every account must have at least one Admin at all times.

### Editor
Day-to-day collaboration access:
- Create, read, update, delete all content
- Manage their own API keys
- View (but not modify) team members
- Cannot access billing settings
- Cannot change security configuration

### Viewer
Read-only access:
- View all content in the workspace
- Cannot create or modify anything
- Cannot access settings
- Useful for clients, stakeholders, or auditors

### Custom Roles (Enterprise Only)
Create granular permission sets:
1. Go to Settings > Team > Roles > Create Custom Role
2. Toggle individual permissions on/off
3. Assign custom role to members

## Inviting Team Members

1. Navigate to **Settings > Team > Members**
2. Click **"Invite Member"**
3. Enter email address (or multiple emails, comma-separated)
4. Select role for each invitee
5. Optionally write a personal message to the invite email
6. Click **"Send Invitations"**

Invited members receive an email to create their password. Invitation links expire after **72 hours**. Resend from Settings > Team > Members > Pending Invitations.

## Removing Team Members

1. Settings > Team > Members
2. Click the member's name
3. Click **"Remove from Team"**
4. Confirm removal

**What happens when a member is removed:**
- They lose access immediately
- Their content remains in the workspace (not deleted)
- Their content is reassigned to the Admin who removed them
- They receive an email notification

## Transferring Content Ownership

When a team member leaves, reassign their content:
1. Settings > Team > Members > [Member Name]
2. Click "Reassign Content"
3. Select the new owner
4. Choose which content to transfer (all or specific items)

## Managing Member Permissions

Change a member's role:
1. Settings > Team > Members > Click member
2. Click current role badge to open role selector
3. Select new role
4. Change takes effect immediately

Temporary access (Enterprise):
- Set an expiry date on a member's access
- Settings > Team > Members > [Member] > Access Expires > Set Date

## Single Sign-On (SSO) User Management (Enterprise)

When SSO is enabled:
- Users are provisioned automatically on first login via SSO
- Role assignment can be mapped from your identity provider's groups
- Configure role mapping: Settings > Security > SSO > Attribute Mapping

SCIM provisioning:
- Automate user creation and deprovisioning from your identity provider
- Enable at: Settings > Security > SCIM Provisioning
- Supported providers: Okta, Azure AD, OneLogin
- When a user is deactivated in your IdP, their account is suspended automatically

## Department and Group Organization (Professional and Enterprise)

Create groups for organized permission management:
1. Settings > Team > Groups > Create Group
2. Name the group (e.g., "Engineering", "Marketing")
3. Add members to the group
4. Assign resources to the group instead of individual members

Benefits:
- Add one person to a group instead of granting 20 individual permissions
- When someone joins or leaves a team, update group membership once
- Groups appear in the member picker when sharing content

## Guest Access

Invite external collaborators who should not have full team access:
- Guests can only access specific content you share with them
- Guests cannot see the team member list or other settings
- Guest seats are billed at 50% of a regular seat cost
- Invite guests: Settings > Team > Guests > Invite Guest
