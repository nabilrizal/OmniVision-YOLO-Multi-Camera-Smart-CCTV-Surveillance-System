# 📖 HMTE Website - Project Documentation

**Last Updated:** May 6, 2026  
**Version:** 1.0.0  
**Status:** Production Ready ✅

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Architecture](#architecture)
4. [Database Schema](#database-schema)
5. [API Endpoints](#api-endpoints)
6. [Security Features](#security-features)
7. [Project Structure](#project-structure)
8. [Setup & Development](#setup--development)
9. [Deployment](#deployment)
10. [Common Issues & Solutions](#common-issues--solutions)
11. [Development Workflow](#development-workflow)

---

## Project Overview

**HMTE Website** adalah platform website untuk **Himpunan Mahasiswa Teknik Elektro (HMTE)** dengan fitur:

- 📰 **News Management** - Publikasi berita dengan audit logging
- 👥 **Leadership** - Struktur organisasi & anggota aktif
- 📅 **Events** - Manajemen acara & dokumentasi
- 💡 **Insights** - Artikel & panduan teknis
- 📊 **Admin Dashboard** - Monitoring aktivitas dengan audit logs
- 📧 **Contact Form** - Penerimaan pesan dari pengunjung
- 🎬 **YouTube Integration** - Embed video & playlist
- 🔒 **Security** - JWT auth, CSRF protection, rate limiting

### Target Users

- **Public Users** - Mengakses konten berita & informasi
- **Admin/Editor** - Mengelola konten & monitoring
- **Leadership** - Mengelola struktur organisasi

---

## Tech Stack

### Backend

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Runtime** | Node.js | Latest | JavaScript runtime |
| **Framework** | Express.js | 4.18.2 | Web framework & routing |
| **Language** | TypeScript | 5.3.3 | Type-safe development |
| **ORM** | TypeORM | 0.3.28 | Database management |
| **Database** | PostgreSQL | 14+ | Relational database |
| **Auth** | JWT | 9.0.0 | Token-based authentication |
| **Validation** | Joi/express-validator | Latest | Input validation |
| **Security** | Helmet | 8.1.0 | Security headers |
| **Rate Limiting** | express-rate-limit | 8.3.2 | DoS protection |
| **CSRF** | csurf | 1.11.0 | CSRF attack prevention |
| **File Upload** | Multer | 1.4.5 | Multipart form handling |
| **Encryption** | bcryptjs | 2.4.3 | Password hashing |

### Frontend

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Runtime** | Node.js | Latest | JavaScript runtime |
| **Framework** | React | 18.2.0 | UI library |
| **Language** | TypeScript | 5.2.2 | Type-safe development |
| **Build Tool** | Vite | 5.0.8 | Fast build & dev server |
| **Router** | React Router | 6.20.1 | Client-side routing |
| **HTTP Client** | Axios | 1.6.7 | API communication |
| **Styling** | Tailwind CSS | 3.4.1 | Utility-first CSS |
| **Icons** | Lucide React | 0.294.0 | Icon components |

### DevOps & Deployment

- **Containerization** - Docker & Docker Compose
- **Web Server** - Nginx (frontend)
- **Database** - PostgreSQL (or Supabase)
- **Scripting** - Bash scripts untuk automation

---

## Architecture

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                      HMTE Website                            │
└─────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┴─────────────┐
                │                           │
        ┌───────▼────────┐         ┌───────▼────────┐
        │   FRONTEND     │         │    BACKEND     │
        │  (React + TS)  │         │  (Express+TS)  │
        └───────┬────────┘         └───────┬────────┘
                │                          │
        ┌───────▼─────────┐        ┌───────▼────────────────┐
        │ Build: Vite     │        │ Routes & Controllers   │
        │ Styling: TWCSs  │        │ ├─ Auth (JWT)         │
        │ UI: React 18    │        │ ├─ News CRUD          │
        │ Router: RRD v6  │        │ ├─ Events CRUD        │
        │ API: Axios      │        │ ├─ Upload (JWT+audit) │
        └───────┬─────────┘        │ ├─ Contact            │
                │                  │ ├─ Leadership         │
                │                  │ └─ YouTube            │
                │                  └───────┬────────────────┘
                │                          │
                │     HTTPS/REST API       │
                └──────────────────────────┤
                                          │
                                 ┌────────▼─────────┐
                                 │   PostgreSQL     │
                                 │   Database       │
                                 │                  │
                                 │ Tables:          │
                                 │ ├─ users         │
                                 │ ├─ news          │
                                 │ ├─ events        │
                                 │ ├─ contacts      │
                                 │ ├─ insights      │
                                 │ ├─ leadership    │
                                 │ ├─ proker        │
                                 │ ├─ youtube       │
                                 │ └─ audit_logs    │
                                 └──────────────────┘
```

### Backend Architecture (MVC Pattern)

```
src/
├── server.ts (Entry point + middleware setup)
├── database.ts (TypeORM configuration)
├── config/
│   └── database.ts (Database connection options)
├── middleware/
│   ├── auth.ts (JWT authentication)
│   ├── csrf.ts (CSRF protection)
│   ├── rateLimiter.ts (Rate limiting)
│   └── security.ts (Security headers)
├── routes/ (Express routers)
│   ├── auth.ts (Login, register, logout)
│   ├── news.ts (News CRUD)
│   ├── events.ts (Events CRUD)
│   ├── upload.ts (Image upload - JWT protected)
│   ├── contact.ts (Contact form)
│   ├── insights.ts (Insights CRUD)
│   ├── leadership.ts (Leadership CRUD)
│   ├── proker.ts (Work programs CRUD)
│   ├── youtube.ts (YouTube data)
│   └── admin.ts (Admin dashboard)
├── controllers/ (Business logic)
├── entities/ (TypeORM entities)
│   ├── User.entity.ts
│   ├── News.entity.ts
│   ├── Event.entity.ts
│   ├── Contact.entity.ts
│   ├── Insight.entity.ts
│   ├── Leadership.entity.ts
│   ├── Proker.entity.ts
│   ├── YouTube.entity.ts
│   └── AuditLog.entity.ts
├── models/ (MongoDB models - deprecated)
├── utils/
│   ├── auditLog.ts (Audit logging functions)
│   ├── encryption.ts (Encryption utilities)
│   ├── tokenManager.ts (JWT token management)
│   └── loggingSanitization.ts (Safe logging)
└── scripts/ (Utility scripts)
    ├── seed-news.ts (Database seeding)
    └── test-*.ts (Test scripts)
```

### Frontend Architecture

```
src/
├── main.tsx (React entry point)
├── App.tsx (Root component + routing)
├── api/
│   └── client.ts (Axios configuration + API calls)
├── components/ (Reusable UI components)
│   ├── Navbar.tsx
│   ├── Hero.tsx
│   ├── Footer.tsx
│   ├── News.tsx
│   ├── UpcomingEvents.tsx
│   ├── YouTube.tsx
│   ├── Login.tsx
│   ├── SecurityDashboard.tsx
│   ├── AuditLogsTable.tsx
│   ├── ImageUpload.tsx
│   ├── ImageCrop.tsx
│   └── ... (other components)
├── pages/ (Page components)
│   ├── Home.tsx
│   ├── Berita.tsx (News list)
│   ├── BeritaDetail.tsx (News detail)
│   ├── AdminDashboard.tsx
│   ├── About.tsx
│   ├── Contact.tsx
│   ├── Insights.tsx
│   ├── Structure.tsx (Leadership)
│   ├── WorkProgram.tsx (Proker)
│   └── Sponsor.tsx
├── hooks/ (Custom React hooks)
│   ├── useAuditLogs.ts
│   └── useScrollAnimation.ts
├── styles/ (Global styles)
├── utils/ (Utility functions)
└── public/ (Static assets)
    ├── images/
    └── documents/
```

---

## Database Schema

### Entity Relationships

```
User (1) ─→ (M) AuditLog
User (1) ─→ (M) News (created by user)
User (1) ─→ (M) Event (created by user)
User (1) ─→ (M) Contact (creator/admin)
User (1) ─→ (M) Insight (created by user)
```

### Tables Detail

#### 1. **users** table

```sql
CREATE TABLE users (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name VARCHAR(255) NOT NULL,
  email VARCHAR(255) UNIQUE NOT NULL,
  password VARCHAR(255) NOT NULL,
  role ENUM('admin', 'editor', 'viewer') DEFAULT 'viewer',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Fields:**
- `id` - Unique identifier (UUID)
- `name` - User full name
- `email` - Email address (unique)
- `password` - Hashed password (bcryptjs)
- `role` - User role (admin/editor/viewer)
  - **admin** - Full access
  - **editor** - Can create/edit content
  - **viewer** - Can only view content
- `createdAt` - Account creation time
- `updatedAt` - Last update time

#### 2. **news** table

```sql
CREATE TABLE news (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  title VARCHAR(255) NOT NULL,
  content TEXT NOT NULL,
  image_url TEXT,
  author_id UUID REFERENCES users(id),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### 3. **events** table

```sql
CREATE TABLE events (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  title VARCHAR(255) NOT NULL,
  description TEXT,
  date TIMESTAMP NOT NULL,
  location VARCHAR(255),
  image_url TEXT,
  created_by UUID REFERENCES users(id),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### 4. **contacts** table

```sql
CREATE TABLE contacts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name VARCHAR(255) NOT NULL,
  email VARCHAR(255) NOT NULL,
  message TEXT NOT NULL,
  status ENUM('new', 'read', 'replied') DEFAULT 'new',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### 5. **audit_logs** table

```sql
CREATE TABLE audit_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id UUID REFERENCES users(id),
  action VARCHAR(100) NOT NULL,
  resource VARCHAR(100),
  resource_id VARCHAR(255),
  status ENUM('SUCCESS', 'FAILED') NOT NULL,
  ip_address VARCHAR(45),
  user_agent TEXT,
  reason TEXT,
  severity ENUM('LOW', 'MEDIUM', 'HIGH', 'CRITICAL'),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Audit Actions tracked:**
- `LOGIN_SUCCESS`, `LOGIN_FAILED`
- `IMAGE_UPLOAD`, `FILE_DELETE`
- `CONTENT_CREATE`, `CONTENT_UPDATE`, `CONTENT_DELETE`
- `ADMIN_ACTION`
- `UNAUTHORIZED_ACCESS`

#### 6. **Other tables**

- **insights** - Article & guides
- **leadership** - Organization structure
- **proker** - Work programs
- **youtube** - YouTube integration data

---

## API Endpoints

### Authentication Endpoints

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| POST | `/api/auth/register` | ❌ | Register new user |
| POST | `/api/auth/login` | ❌ | Login with email/password |
| POST | `/api/auth/logout` | ✅ | Logout (invalidate token) |
| GET | `/api/auth/me` | ✅ | Get current user info |

**Authentication Headers:**
```bash
Authorization: Bearer <jwt_token>
```

**Example Login Request:**
```json
POST /api/auth/login
{
  "email": "user@example.com",
  "password": "Password123"
}

Response:
{
  "success": true,
  "token": "eyJhbGciOiJIUzI1NiIs...",
  "user": {
    "id": "uuid",
    "name": "John Doe",
    "email": "user@example.com",
    "role": "editor"
  }
}
```

### News Endpoints

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| GET | `/api/news` | ❌ | Get all news (public) |
| GET | `/api/news/:id` | ❌ | Get news detail |
| POST | `/api/news` | ✅ (editor+) | Create news |
| PUT | `/api/news/:id` | ✅ (editor+) | Update news |
| DELETE | `/api/news/:id` | ✅ (admin) | Delete news |

### Events Endpoints

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| GET | `/api/events` | ❌ | Get all events |
| GET | `/api/events/:id` | ❌ | Get event detail |
| POST | `/api/events` | ✅ (editor+) | Create event |
| PUT | `/api/events/:id` | ✅ (editor+) | Update event |
| DELETE | `/api/events/:id` | ✅ (admin) | Delete event |

### Upload Endpoints

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| POST | `/api/upload/image` | ✅ (JWT) | Upload image |

**File Upload Request:**
```bash
POST /api/upload/image
Authorization: Bearer <token>
Content-Type: multipart/form-data

Body:
- image: <binary_file>

Constraints:
- Max size: 5MB
- Allowed types: JPEG, PNG, WebP, GIF
- Returns: Base64 encoded data URL
```

### Contact Endpoints

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| GET | `/api/csrf-token` | ❌ | Get CSRF token |
| POST | `/api/contact` | ❌ | Submit contact form |
| GET | `/api/contact` | ✅ (admin) | Get all contacts |

### Admin Endpoints

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| GET | `/api/admin/audit-logs` | ✅ (admin) | Get audit logs |
| GET | `/api/admin/statistics` | ✅ (admin) | Get system stats |
| GET | `/api/admin/health` | ❌ | Health check |

---

## Security Features

### 1. Authentication & Authorization

**JWT (JSON Web Tokens)**
- Token expiry: 7 days
- Secret: Minimum 32 characters (required)
- Stored in: Authorization header

**Password Requirements:**
- Minimum 8 characters
- Must contain uppercase letter
- Must contain lowercase letter
- Must contain number
- Hashed with bcryptjs (cost: 10)

**Role-Based Access Control (RBAC):**
- **admin** - Full system access
- **editor** - Can create/edit content
- **viewer** - Read-only access

### 2. CSRF Protection

**Implementation:**
- Server generates CSRF token
- Token stored in HttpOnly cookie
- Frontend includes token in `X-CSRF-Token` header
- Automatic verification for POST/PUT/DELETE

**Exempt Endpoints:**
- `/api/upload/*` - Protected by JWT
- `/api/auth/*` - Special handling
- `/api/contact` - Special handling

### 3. Rate Limiting

**Global Limits (applied to `/api/*`):**
- GET requests: 200 per 15 minutes
- POST requests: 50 per 15 minutes

**Endpoint-Specific Limits:**
- Login: 5 attempts per 15 minutes
- Upload: 10 per 15 minutes
- Contact form: 5 per 15 minutes

### 4. Security Headers

**Helmet.js** provides:
- `X-Frame-Options` - Clickjacking protection
- `X-Content-Type-Options` - MIME sniffing prevention
- `X-XSS-Protection` - XSS protection
- `Strict-Transport-Security` - HTTPS enforcement
- `Content-Security-Policy` - XSS & injection prevention

### 5. Input Validation & Sanitization

- **express-validator** - Schema validation
- **express-mongo-sanitize** - NoSQL injection prevention
- **Joi** - Additional validation

**Example Validation:**
```typescript
// Email format validation
const email = validator.isEmail(input.email)

// NoSQL injection prevention
// Input: { "$ne": null } → Sanitized
```

### 6. Audit Logging

**Every sensitive action logged:**
- User login/logout
- Content creation/modification/deletion
- File uploads
- Unauthorized access attempts
- Admin actions

**Logged Information:**
- User ID
- IP Address
- User Agent
- Timestamp
- Action type
- Resource details
- Status (SUCCESS/FAILED)

### 7. CORS Protection

**Allowed Origins:**
- `http://localhost:3000` (dev)
- `http://localhost:3173` (dev)
- Frontend URL (from env)

**Allowed Methods:**
- GET, POST, PUT, DELETE

**Allowed Headers:**
- Content-Type
- Authorization
- X-CSRF-Token

---

## Project Structure

### Root Level

```
d:\Workspace\Website\WIBAWA\2026\
├── backend/                          # Express backend
│   ├── src/                         # Source code
│   ├── Dockerfile                   # Docker image config
│   ├── package.json                 # Dependencies
│   └── tsconfig.json               # TypeScript config
├── frontend/                         # React frontend
│   ├── src/                         # Source code
│   ├── public/                      # Static assets
│   ├── Dockerfile                  # Docker image config
│   ├── nginx.conf                  # Nginx config
│   ├── package.json                # Dependencies
│   └── vite.config.ts              # Vite config
├── docker-compose.yml              # Container orchestration
├── deploy-production.sh            # Production deployment script
├── verify-system.sh                # System verification script
└── PROJECT_DOCUMENTATION.md        # This file
```

### Backend Structure

```
backend/
├── src/
│   ├── server.ts                   # Express app entry point
│   ├── database.ts                 # TypeORM DataSource
│   ├── config/
│   │   └── database.ts            # Database configuration
│   ├── middleware/
│   │   ├── auth.ts                # JWT authentication
│   │   ├── csrf.ts                # CSRF protection
│   │   ├── rateLimiter.ts         # Rate limiting
│   │   └── security.ts            # Security headers
│   ├── routes/
│   │   ├── auth.ts                # Auth routes
│   │   ├── news.ts                # News CRUD
│   │   ├── events.ts              # Events CRUD
│   │   ├── upload.ts              # File upload
│   │   ├── contact.ts             # Contact form
│   │   ├── insights.ts            # Insights CRUD
│   │   ├── leadership.ts          # Leadership CRUD
│   │   ├── proker.ts              # Proker CRUD
│   │   ├── youtube.ts             # YouTube integration
│   │   └── admin.ts               # Admin dashboard
│   ├── entities/
│   │   ├── User.entity.ts
│   │   ├── News.entity.ts
│   │   ├── Event.entity.ts
│   │   ├── Contact.entity.ts
│   │   ├── Insight.entity.ts
│   │   ├── Leadership.entity.ts
│   │   ├── Proker.entity.ts
│   │   ├── YouTube.entity.ts
│   │   ├── AuditLog.entity.ts
│   │   └── index.ts
│   ├── controllers/                # Business logic
│   ├── models/                     # MongoDB models (deprecated)
│   ├── utils/
│   │   ├── auditLog.ts            # Audit logging functions
│   │   ├── encryption.ts          # Encryption utilities
│   │   ├── tokenManager.ts        # JWT management
│   │   └── loggingSanitization.ts # Safe logging
│   └── scripts/
│       ├── seed-news.sh           # Bash seeding script
│       ├── seed-news.ts           # TypeScript seeding
│       ├── test-upload.ts         # Upload tests
│       └── test-system.ts         # Integration tests
├── Dockerfile                      # Docker image
├── package.json                   # NPM dependencies
├── tsconfig.json                  # TypeScript config
└── SECURITY_IMPLEMENTATION.md     # Security docs
```

### Frontend Structure

```
frontend/
├── src/
│   ├── main.tsx                   # React entry point
│   ├── App.tsx                    # Root component + routing
│   ├── api/
│   │   └── client.ts              # Axios configuration
│   ├── components/
│   │   ├── Navbar.tsx             # Navigation
│   │   ├── Hero.tsx               # Hero section
│   │   ├── Footer.tsx             # Footer
│   │   ├── News.tsx               # News component
│   │   ├── UpcomingEvents.tsx      # Events display
│   │   ├── YouTube.tsx            # YouTube embed
│   │   ├── Login.tsx              # Login form
│   │   ├── SecurityDashboard.tsx  # Admin dashboard
│   │   ├── AuditLogsTable.tsx     # Audit logs display
│   │   ├── ImageUpload.tsx        # Image upload
│   │   ├── ImageCrop.tsx          # Image cropping
│   │   ├── Facilities.tsx         # Facilities section
│   │   ├── Insight.tsx            # Insight card
│   │   ├── ContactMessagesTable.tsx # Contact messages
│   │   └── ... (other components)
│   ├── pages/
│   │   ├── Home.tsx               # Homepage
│   │   ├── Berita.tsx             # News list
│   │   ├── BeritaDetail.tsx       # News detail
│   │   ├── AdminDashboard.tsx     # Admin panel
│   │   ├── About.tsx              # About page
│   │   ├── Contact.tsx            # Contact page
│   │   ├── Insights.tsx           # Insights list
│   │   ├── Structure.tsx          # Leadership structure
│   │   ├── WorkProgram.tsx        # Work programs
│   │   └── Sponsor.tsx            # Sponsors page
│   ├── hooks/
│   │   ├── useAuditLogs.ts        # Fetch audit logs
│   │   └── useScrollAnimation.ts  # Scroll animations
│   ├── styles/
│   │   └── index.css              # Global styles
│   ├── utils/                     # Utility functions
│   └── public/
│       ├── images/                # Static images
│       └── documents/             # Static documents
├── Dockerfile                     # Docker image
├── nginx.conf                     # Nginx config
├── package.json                  # NPM dependencies
├── tsconfig.json                # TypeScript config
├── vite.config.ts               # Vite build config
└── tailwind.config.js           # Tailwind CSS config
```

---

## Setup & Development

### Prerequisites

- **Node.js** v18+ (download from nodejs.org)
- **PostgreSQL** v14+ (or Supabase account)
- **Docker** & **Docker Compose** (optional, for containerized setup)
- **Git** (for version control)
- **VSCode** (recommended editor)

### 1. Environment Setup

#### Backend (.env file)

Create `backend/.env`:

```bash
# Server
PORT=5000
NODE_ENV=development
FRONTEND_URL=http://localhost:5173

# Security (CRITICAL!)
# Generate with: node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
JWT_SECRET=your-32-character-secret-key-here
JWT_EXPIRE=7d

# Database (PostgreSQL)
DB_HOST=localhost
DB_PORT=5432
DB_USERNAME=hmte
DB_PASSWORD=hmte
DB_NAME=hmte_production
DB_SYNC=true              # Auto-sync entities (dev only)

# Logging
LOG_LEVEL=debug
```

#### Frontend (.env.local file)

Create `frontend/.env.local`:

```bash
VITE_API_URL=http://localhost:5000/api
VITE_APP_NAME=HMTE Website
```

### 2. Installation

#### Backend

```bash
cd backend
npm install
npm run build
```

#### Frontend

```bash
cd frontend
npm install
npm run build
```

### 3. Database Setup

#### Option A: Local PostgreSQL

```bash
# Windows (using PostgreSQL installer)
psql -U postgres

# Create database
CREATE DATABASE hmte_production;
CREATE USER hmte WITH PASSWORD 'hmte';
ALTER ROLE hmte SET client_encoding TO 'utf8';
ALTER ROLE hmte SET default_transaction_isolation TO 'read committed';
ALTER ROLE hmte SET default_transaction_deferrable TO on;
ALTER ROLE hmte SET default_transaction_read_only TO off;
GRANT ALL PRIVILEGES ON DATABASE hmte_production TO hmte;
```

#### Option B: Docker PostgreSQL

```bash
docker run -d \
  --name hmte-postgres \
  -e POSTGRES_USER=hmte \
  -e POSTGRES_PASSWORD=hmte \
  -e POSTGRES_DB=hmte_production \
  -p 5432:5432 \
  postgres:14-alpine
```

#### Option C: Supabase (Recommended)

1. Go to https://supabase.com
2. Create new project
3. Copy connection string to `.env`:

```bash
DB_HOST=your-project.supabase.co
DB_PORT=5432
DB_USERNAME=postgres
DB_PASSWORD=your-password
DB_NAME=postgres
```

### 4. Run Development Server

#### Terminal 1 - Backend

```bash
cd backend
npm run dev
# Runs on http://localhost:5000
```

#### Terminal 2 - Frontend

```bash
cd frontend
npm run dev
# Runs on http://localhost:5173
```

### 5. Access Application

- **Frontend**: http://localhost:5173
- **API**: http://localhost:5000/api
- **API Health**: http://localhost:5000/api/health

### 6. Test Data

Seed database dengan data demo:

```bash
cd backend
npm run seed
```

### Default Test Credentials

```
Email: admin@hmte.com
Password: AdminPassword123
Role: admin
```

---

## Deployment

### 1. Production Build

#### Backend

```bash
cd backend
npm run build
npm start
```

#### Frontend

```bash
cd frontend
npm run build
```

### 2. Docker Deployment

#### Build Images

```bash
# Backend
docker build -t hmte-backend:latest ./backend

# Frontend
docker build -t hmte-frontend:latest ./frontend
```

#### Run with Docker Compose

```bash
# Set environment variables
export JWT_SECRET=$(node -e "console.log(require('crypto').randomBytes(32).toString('hex'))")
export MONGO_PASSWORD=secure_password_here

# Start services
docker-compose up -d

# Check logs
docker-compose logs -f backend
docker-compose logs -f frontend
```

### 3. Environment Variables (Production)

**Critical variables to set:**
- `JWT_SECRET` - Generate strong random value
- `DB_PASSWORD` - Strong database password
- `NODE_ENV` - Set to `production`
- `FRONTEND_URL` - Production frontend URL
- `DB_HOST` - Production database host

### 4. Database Migrations

TypeORM auto-syncs entities in development. For production:

```bash
# Create migration
npm run migration:create -- -n CreateTables

# Run migrations
npm run migration:run

# Revert migration
npm run migration:revert
```

### 5. Deployment Verification

```bash
# Check backend health
curl http://your-domain/api/health

# Check frontend loads
curl -I http://your-domain
```

---

## Common Issues & Solutions

### Issue 1: "Cannot find module 'typeorm'"

**Solution:**
```bash
cd backend
npm install typeorm pg reflect-metadata --legacy-peer-deps
npm run build
```

### Issue 2: Database Connection Failed

**Checklist:**
- ✅ PostgreSQL running (check port 5432)
- ✅ Database exists (`hmte_production`)
- ✅ User credentials correct in `.env`
- ✅ DB_SYNC=true for auto-migration

**Fix:**
```bash
# Verify connection
psql -h localhost -U hmte -d hmte_production

# Test in backend
npm run dev
# Should show "DataSource initialized"
```

### Issue 3: CORS Error from Frontend

**Solution:**
- Verify `FRONTEND_URL` in backend `.env` matches frontend URL
- Check CORS middleware in `backend/src/server.ts`
- Add frontend URL to allowed origins:

```typescript
// In server.ts
app.use(cors({
  origin: ['http://localhost:5173', 'YOUR_FRONTEND_URL'],
  credentials: true,
}));
```

### Issue 4: JWT Token Expired

**Solution:**
- Extend `JWT_EXPIRE` in `.env`
- Or implement token refresh mechanism
- Current: 7 days

### Issue 5: Rate Limiting Blocking Requests

**Solution:**
- Check rate limiter limits in `backend/src/middleware/rateLimiter.ts`
- In development, disable or increase limits:

```typescript
const limiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 100, // 100 requests per windowMs
  // Add this to disable in dev:
  skip: process.env.NODE_ENV === 'development',
});
```

### Issue 6: File Upload Not Working

**Checklist:**
- ✅ JWT token provided in Authorization header
- ✅ File size < 5MB
- ✅ File type is JPEG/PNG/WebP/GIF
- ✅ `/api/upload/image` endpoint used
- ✅ FormData with `image` field sent

**Debug:**
```bash
# Check upload logs in backend console
# Should show: [UPLOAD] Authenticated user can upload
```

### Issue 7: TypeScript Compilation Errors

**Solution:**
```bash
# Clean build
rm -rf dist
npm run build

# If still failing, check tsconfig.json
# Ensure strict mode compatible with code
```

---

## Development Workflow

### 1. Creating New API Endpoint

**Step 1: Create Entity (if needed)**

```typescript
// backend/src/entities/NewEntity.entity.ts
import { Entity, PrimaryGeneratedColumn, Column } from 'typeorm';

@Entity('new_entities')
export class NewEntity {
  @PrimaryGeneratedColumn('uuid')
  id: string;

  @Column({ type: 'varchar', length: 255 })
  name: string;

  @CreateDateColumn()
  createdAt: Date;
}
```

**Step 2: Create Route**

```typescript
// backend/src/routes/newentity.ts
import express from 'express';
import { authenticate } from '../middleware/auth';

const router = express.Router();

// GET all (public)
router.get('/', async (req, res) => {
  try {
    // Your logic here
    res.json({ data: [] });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// POST create (requires auth)
router.post('/', authenticate, async (req, res) => {
  try {
    // Your logic here
    res.status(201).json({ data: {} });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

export default router;
```

**Step 3: Register Route in server.ts**

```typescript
// backend/src/server.ts
import newEntityRoutes from './routes/newentity';

app.use('/api/newentity', newEntityRoutes);
```

### 2. Creating New Frontend Page

**Step 1: Create Page Component**

```typescript
// frontend/src/pages/NewPage.tsx
import React from 'react';
import api from '../api/client';

export default function NewPage() {
  const [data, setData] = React.useState([]);
  const [loading, setLoading] = React.useState(true);

  React.useEffect(() => {
    const fetchData = async () => {
      try {
        const response = await api.get('/newentity');
        setData(response.data.data);
      } catch (error) {
        console.error('Error:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, []);

  if (loading) return <div>Loading...</div>;

  return (
    <div className="container mx-auto p-4">
      <h1 className="text-3xl font-bold mb-4">New Page</h1>
      {/* Your JSX here */}
    </div>
  );
}
```

**Step 2: Add Route in App.tsx**

```typescript
// frontend/src/App.tsx
import NewPage from './pages/NewPage';

// In router configuration:
{
  path: '/newpage',
  element: <NewPage />
}
```

### 3. Adding Authentication to Route

```typescript
// backend/src/routes/example.ts
import { authenticate } from '../middleware/auth';

// This route requires valid JWT token
router.post('/protected', authenticate, async (req, res) => {
  const userId = req.userId; // Set by authenticate middleware
  const userRole = req.userRole; // admin | editor | viewer

  // Check role
  if (userRole !== 'admin') {
    return res.status(403).json({ error: 'Admin only' });
  }

  res.json({ data: 'Only admin can see this' });
});
```

### 4. Adding Audit Logging

```typescript
// backend/src/routes/example.ts
import { logAudit } from '../utils/auditLog';

router.post('/important-action', authenticate, async (req, res) => {
  try {
    // Do something important...

    // Log success
    await logAudit(req, {
      action: 'IMPORTANT_ACTION',
      resource: 'example',
      resourceId: 'resource-123',
      status: 'SUCCESS',
      reason: 'Action completed successfully'
    });

    res.json({ success: true });
  } catch (error) {
    // Log failure
    await logAudit(req, {
      action: 'IMPORTANT_ACTION',
      resource: 'example',
      resourceId: 'resource-123',
      status: 'FAILED',
      reason: error.message,
      severity: 'HIGH'
    });

    res.status(500).json({ error: error.message });
  }
});
```

### 5. Testing API Endpoints

Using cURL or Postman:

```bash
# GET without auth
curl http://localhost:5000/api/news

# POST with auth
curl -X POST http://localhost:5000/api/news \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "New News",
    "content": "News content"
  }'

# Upload image
curl -X POST http://localhost:5000/api/upload/image \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "image=@path/to/image.jpg"
```

### 6. Git Workflow

```bash
# Create feature branch
git checkout -b feature/new-feature

# Make changes
git add .
git commit -m "feat: add new feature"

# Push to remote
git push origin feature/new-feature

# Create pull request
# After review, merge to main
```

---

## Key Recommendations

### Security - PRIORITY 1 (High)

- ☐ Use Supabase for PostgreSQL database
- ☐ Enable SSL/HTTPS in production
- ☐ Add email verification for new users
- ☐ Implement password reset flow
- ☐ Add 2FA authentication
- ☐ Monitor audit logs regularly
- ☐ Keep dependencies updated

### Features - PRIORITY 2 (Medium)

- ☐ Image compression
- ☐ EXIF data sanitization
- ☐ Token refresh mechanism
- ☐ Email notifications
- ☐ Search functionality
- ☐ Pagination for large lists
- ☐ Export data to PDF/CSV

### Infrastructure - PRIORITY 3 (Low)

- ☐ CDN integration for static assets
- ☐ Caching strategy (Redis)
- ☐ Load balancing
- ☐ Database backups
- ☐ Monitoring & alerting
- ☐ Log aggregation

---

## Quick Reference

### Useful Commands

```bash
# Backend
npm run dev              # Start dev server
npm run build           # Build for production
npm start               # Run production build
npm run seed            # Seed database
npm run migration:run   # Run migrations

# Frontend
npm run dev             # Start dev server
npm run build           # Build for production
npm run preview         # Preview production build

# Docker
docker-compose up       # Start all services
docker-compose down     # Stop all services
docker-compose logs     # View logs
```

### File Locations

| What | Where |
|------|-------|
| Environment config | `backend/.env` |
| Database config | `backend/src/config/database.ts` |
| Security middleware | `backend/src/middleware/` |
| API routes | `backend/src/routes/` |
| Database entities | `backend/src/entities/` |
| Audit logging | `backend/src/utils/auditLog.ts` |
| Frontend API client | `frontend/src/api/client.ts` |
| Components | `frontend/src/components/` |
| Pages | `frontend/src/pages/` |

### Important Variables

```typescript
// JWT expiry
JWT_EXPIRE=7d

// Rate limiting
- Login: 5 attempts / 15 min
- Upload: 10 requests / 15 min
- Global: 200 GET / 50 POST per 15 min

// File upload
- Max size: 5MB
- Allowed types: JPEG, PNG, WebP, GIF

// Database entities
- Users, News, Events, Contacts
- Insights, Leadership, Proker, YouTube
- AuditLogs (all actions tracked)
```

---

## Support & Troubleshooting

For issues:
1. Check the [Common Issues & Solutions](#common-issues--solutions) section
2. Review logs in backend console
3. Check database connection with: `psql -h localhost -U hmte -d hmte_production`
4. Verify all environment variables are set correctly
5. Run `npm run build` to catch TypeScript errors

For questions about specific features:
- **Authentication**: See `backend/src/middleware/auth.ts`
- **Security**: See `backend/SECURITY_IMPLEMENTATION.md`
- **Database**: See `backend/src/config/database.ts`
- **Routes**: See `backend/src/routes/*.ts`

---

**Documentation Version:** 1.0.0  
**Last Updated:** May 6, 2026  
**Next Review:** May 2027

---

**Note for Future Developers:**
This documentation is designed to be comprehensive yet practical. When you encounter issues or implement new features, please update this document to help the next developer. Keep the Tech Stack, Architecture, and Development Workflow sections current.
