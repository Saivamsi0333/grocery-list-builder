# Grocery List Builder

Paste a week of recipes and get one merged grocery list, grouped by store aisle and saved to your account. It runs on AWS, with a private vLLM server hosting a small open-weight model and a PostgreSQL database for accounts and saved lists.

Final project for CSC/DA/AI 410/510, Fall 2026.

> **Status:** infrastructure (`infra/`) and the FastAPI app (`app/`) are written and tested locally. Section 5 records the checks run on the deployed system.

---

## 1. Proposal

### The user
A person who cooks at home for themselves or a family and plans meals a week at a time, for example a student meal-prepping on a budget or a parent planning dinners.

### What they are trying to do
Turn five to seven recipes into one shopping list they can take to the store.

### Why it is hard today
- Recipes list the same ingredient in different ways ("2 cloves garlic", "1 tsp minced garlic", "garlic, to taste"), so merging by hand is slow and error-prone.
- Quantities have to be added up across recipes, sometimes in different units (cups vs. tablespoons, grams vs. ounces).
- Recipe order does not match store layout, so the shopper walks back and forth across the store.
- The list usually lives on paper or in a notes app, and last week's list is hard to find again.

### One example
1. The user signs in and pastes three recipes: *chicken stir-fry* (1 lb chicken breast, 2 cloves garlic, 1 tbsp soy sauce, 1 red bell pepper, 1 cup rice), *tomato pasta* (8 oz spaghetti, 3 cloves garlic, 1 can crushed tomatoes, 1 onion), and *breakfast burritos* (6 eggs, 4 tortillas, 1 cup shredded cheddar, 1 red bell pepper).
2. The app splits the text into recipes and sends each one to the model, which returns one line per ingredient (`aisle | item | quantity | unit`) with the name normalized and an aisle suggested. The app then merges duplicates and adds up quantities in code, converting units of the same kind (see [How the model is used](#how-the-model-is-used)).
3. The app shows the result:

   | Aisle | Item | Qty | From |
   |---|---|---|---|
   | Produce | Garlic | 5 cloves | stir-fry, pasta |
   | Produce | Red bell pepper | 2 | stir-fry, burritos |
   | Produce | Onion | 1 | pasta |
   | Meat & seafood | Chicken breast | 1 lb | stir-fry |
   | Dairy & eggs | Eggs | 6 | burritos |
   | Dairy & eggs | Shredded cheddar | 1 cup | burritos |
   | Pasta, rice & grains | Spaghetti | 8 oz | pasta |
   | Pasta, rice & grains | Rice | 1 cup | stir-fry |
   | Canned goods | Crushed tomatoes | 1 can | pasta |
   | Bakery | Tortillas | 4 | burritos |
   | Condiments & sauces | Soy sauce | 1 tbsp | stir-fry |

4. The user edits anything that looks wrong, names the list "Week of Dec 14", and saves it. In the store they open it on their phone and tick items off aisle by aisle.

### Cloud resources the workflow depends on

| Resource | Capability it provides | What the user would lose without it |
|---|---|---|
| EC2 `m7i-flex.large` running **vLLM** (private subnet) | Serves an open-weight LLM (Qwen2.5-1.5B-Instruct) through an OpenAI-compatible API | Most laptops and every phone can't comfortably run the model. Without it, the user would have to install and run a model locally to merge and categorize ingredients. |
| EC2 `t3.micro` **app host** (public subnet) | Always-on web UI and API, sessions, role checks, and the only public entry point | The list would be available only on one machine, and nothing would enforce accounts or keep the model private. |
| **RDS PostgreSQL** `db.t4g.micro` (private subnets) | Durable storage for users, sessions and saved lists, with automated backups | Saved lists would disappear when the app restarts and wouldn't be available from another device. |
| **Secrets Manager** | Holds the DB password, vLLM API key and session key outside the repository | Credentials would end up in code or config files. |
| **VPC + security groups** | Keep vLLM and the DB off the public internet. Only the app host can reach them. | Anyone could call the model or the database directly. |
| **CloudFormation** | Rebuilds the whole stack from code and tears it down cleanly | Setup would be manual and hard to reproduce, and leftover resources could keep costing money. |

---

## 2. Architecture

![AWS architecture](docs/architecture.png)

Editable diagram (Lucidchart): https://lucid.app/lucidchart/0de92ad0-afef-4ebf-914d-406324c7ec11/view

### Request trace

```
Browser ──HTTP :80──▶ Internet gateway ──▶ App host EC2 (public subnet)
                                             │  FastAPI: check session cookie → look up user + role in Postgres
                                             │
                                             ├─(1) POST http://<vllm-private-ip>:8000/v1/chat/completions
                                             │     Authorization: Bearer <vLLM API key from Secrets Manager>
                                             │     ──▶ vLLM EC2 (private subnet, Qwen2.5-1.5B-Instruct on CPU)
                                             │
                                             └─(2) INSERT INTO grocery_lists (owner_id, ...) ──▶ RDS PostgreSQL :5432 (private subnets)
```

| Component | Where it runs | Who can reach it |
|---|---|---|
| Web UI + REST API (FastAPI, Docker) | App host EC2, public subnet | **Anyone on the internet, port 80**. This is the only user-facing endpoint. |
| vLLM OpenAI-compatible server | vLLM EC2, private subnet, no public IP | App host security group only, port 8000, plus an API key |
| PostgreSQL | RDS, private subnets, `PubliclyAccessible: false` | App host security group only, port 5432 |
| Admin shell (`create_admin` command) | App host, via SSM Session Manager | AWS account holders with IAM access. No SSH port is open. |

**Cost note:** to stay inside the free tier there is no NAT gateway (about $32/month). The app host also acts as a NAT instance (`SourceDestCheck: false` plus iptables masquerade) so the vLLM host can pull the Docker image and model weights.

### Data model

- `users(id, username UNIQUE, password_hash, role CHECK (role IN ('admin','user')), created_at)`. Passwords are hashed with Argon2id.
- `sessions(id, user_id → users ON DELETE CASCADE, token_hash UNIQUE, created_at, expires_at)`. The browser holds a random token in an HttpOnly cookie, and the database stores only its HMAC-SHA256. Every request looks the session up, so logging out (deleting the row) or deleting the user (cascade) ends access at once. Sessions expire after 12 hours.
- `grocery_lists(id, owner_id → users ON DELETE CASCADE, title, recipes_text, items JSONB, model_name, latency_ms, created_at)`

### API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/login` (form), `/api/login` (JSON) | none | Username + password sign-in, sets the session cookie |
| POST | `/logout` | session | Deletes the server-side session |
| GET | `/api/me` | session | The signed-in user and role |
| POST | `/api/lists/generate` | session | Sends recipes to vLLM and returns the merged list (not saved yet) |
| POST | `/api/lists` | session | Saves a list. The owner always comes from the session, never the request. |
| GET | `/api/lists`, `/api/lists/{id}` | session | Lists or reads saved lists. Returns 404 unless `owner_id` = caller. |
| DELETE | `/api/lists/{id}` | session | Deletes one of the caller's lists |
| GET, POST | `/api/admin/users` | session + **admin** | Lists users, creates a regular user (403 for anyone else) |
| DELETE | `/api/admin/users/{id}` | session + **admin** | Deletes a regular user (cascades sessions and lists) |
| GET | `/healthz` | none | App and database health, used by the Docker health check |

Web pages: `/login`, `/` (new list), `/lists`, `/lists/{id}` (shopping view), `/admin` (admins only).

### How the model is used

The model is Qwen2.5-1.5B-Instruct on a CPU-only vLLM host, so the app keeps its job small and does everything else in code:

1. **Split.** Python splits the pasted text into recipes: a title line followed by ingredient lines, or one `Title: a, b, c` line per recipe.
2. **Ask.** Each recipe goes to `/v1/chat/completions` in its own request (up to 4 at a time, which vLLM batches), with a short system prompt, one worked example, `temperature 0`, and the vLLM API key. The model answers with one line per ingredient, `aisle | item | quantity | unit`, which needs about half the output tokens of JSON.
3. **Check.** Python reads the lines, normalizes units, drops a unit the recipe never mentions, and puts common items in their aisle from a keyword table. The model's aisle is used only for items the table does not know.
4. **Merge.** Python merges duplicate items and adds up quantities, converting tablespoons to cups or ounces to pounds where needed. A small model is unreliable at arithmetic, and code is not.

The first version sent the whole week in one request. Tested on the real model, it dropped about half the ingredients. One request per recipe fixed that (see the commit history and section 5).

---

## 3. Repository layout

```
infra/
  cloudformation/
    01-network.yaml    VPC, subnets, route tables, security groups, S3 gateway endpoint
    02-database.yaml   RDS PostgreSQL, Secrets Manager secrets (DB, vLLM key, session key)
    03-compute.yaml    IAM roles, app host (+NAT), vLLM host, private default route
  deploy.sh            deploys the three stacks in order
  teardown.sh          deletes them in reverse order
docs/architecture.png  exported architecture diagram
app/
  app/                 FastAPI package: config, db, models, auth, admin, llm, lists, pages,
                       create_admin, templates/, static/
  tests/               pytest suite (SQLite by default, PostgreSQL with TEST_DATABASE_URL)
  scripts/             check_deployment.py: runs the section 5 checks against the live app
  Dockerfile, docker-compose.yml, requirements.txt, requirements-dev.txt
```

---

## 4. Deploy

### Prerequisites
- AWS account on the free plan, AWS CLI v2 configured (`aws configure`), and the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html).
- Region: `us-east-1` by default. Any region with `m7i-flex.large` works.

### 4.1 Infrastructure (CloudFormation)
```bash
./infra/deploy.sh grocery us-east-1
```
This creates `grocery-network`, then `grocery-database` (RDS takes about 10 minutes), then `grocery-compute`. The last command prints `AppUrl`, `AppInstanceId` and `VllmInstanceId`.

Useful parameter overrides (edit `deploy.sh` or run `aws cloudformation deploy ... --parameter-overrides`):

| Stack | Parameter | Default |
|---|---|---|
| compute | `ModelId` | `Qwen/Qwen2.5-1.5B-Instruct` |
| compute | `VllmImage` | `vllm/vllm-openai-cpu:latest` (pin a tag once it works) |
| compute | `VllmInstanceType` | `m7i-flex.large` |
| compute | `MaxModelLen` / `KvCacheGiB` | `4096` / `1` |
| database | `DBInstanceClass` | `db.t4g.micro` |

No secrets are passed as parameters. RDS generates the DB password and Secrets Manager stores it, and the vLLM API key and session key are generated secrets too.

### 4.2 Check the model server
The first boot pulls the vLLM image and model weights, which takes 5 to 15 minutes.
```bash
aws ssm start-session --target <AppInstanceId>
# on the app host:
source /etc/grocery/app.env
KEY=$(aws secretsmanager get-secret-value --region $AWS_REGION --secret-id $VLLM_API_KEY_SECRET_ARN --query SecretString --output text)
curl -s -H "Authorization: Bearer $KEY" $VLLM_BASE_URL/models
```
To see logs on the vLLM host: `aws ssm start-session --target <VllmInstanceId>`, then `sudo docker logs -f vllm`.

### 4.3 Application
```bash
# on the app host (SSM session; it starts in /usr/bin, so go home first)
cd ~
git clone https://github.com/Saivamsi0333/grocery-list-builder.git && cd grocery-list-builder/app
sudo docker compose --env-file /etc/grocery/app.env up -d --build
```
The CloudFormation user data installs Docker, the compose plugin and git and writes `/etc/grocery/app.env`, but it does not fetch or start the app. The image is built on the app host from the cloned code. To deploy a newer commit later: `cd ~/grocery-list-builder && git pull && cd app && sudo docker compose --env-file /etc/grocery/app.env up -d --build`.
The app reads only ARNs from `/etc/grocery/app.env` and fetches the secret values at startup using the instance role. Check it with `curl -s localhost/healthz` (expects `{"status":"ok","database":"ok"}`), and see logs with `sudo docker compose logs -f app`. Then open `AppUrl` in a browser.

### 4.4 Create the first admin (one-time)
```bash
sudo docker compose exec app python -m app.create_admin
# prompts for username + password; exits with a message if an admin already exists
```

### 4.5 Run the tests (on your own computer)
```bash
cd app
python -m venv .venv && source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements-dev.txt
ruff check . && pytest
```
The tests use SQLite and a fake model server, so they need no AWS access. Set `TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost/test` to run them against PostgreSQL.

### 4.6 Shut down (stop charges)
```bash
./infra/teardown.sh grocery us-east-1
```
This deletes compute, then database (no final snapshot), then network. Check the EC2, RDS and Elastic IP consoles afterwards. To pause instead of deleting, stop both EC2 instances. RDS can be stopped for up to 7 days.

### Expected cost
Within free-tier credits: EC2 `t3.micro` and `m7i-flex.large`, RDS `db.t4g.micro` with 20 GB, and about 30 GB of EBS. Small extra charges: Secrets Manager about $0.40 per secret per month (3 secrets) and the app host's public IPv4 address (about $3.60 per month).

---

## 5. Verification plan and results

Run from your own computer once the app is up (it asks for the admin password and pauses for the restart in check 4):
```bash
pip install httpx
python app/scripts/check_deployment.py http://<AppUrl> --vllm-ip <vLLM private IP> --db-host <RDS endpoint> --load 20
```

Results from the deployed system on 2026-12-14 (00:20 UTC), with the script's throwaway regular user `check35c350` in the role of `alice`:

| # | Check | Expected | Result |
|---|---|---|---|
| 1 | Admin signs in and creates regular user `alice` | 201, user exists | PASS: HTTP 201, user listed |
| 2 | `alice` signs in from a separate browser session, generates and saves a list | list saved with `owner_id` = alice | PASS: 11 items, saved as list 2 (HTTP 201) |
| 3 | `alice` logs out, then submits recipes | 401, redirected to login | PASS: API HTTP 401; page HTTP 303 to `/login` |
| 4 | Restart the app (`docker compose restart`), then `alice` signs in and opens the saved list | list returned | PASS: HTTP 200, 11 items |
| 5 | `alice` calls `POST /api/admin/users` | 403, no row added | PASS: HTTP 403, no user added |
| 6 | Admin deletes `alice`. Both of her signed-in sessions request the list. | 401 for both | PASS: before [200, 200], delete HTTP 204, after [401, 401] |
| 7 | Fresh login with `alice`'s credentials | fails | PASS: HTTP 401 |
| 8 | `curl` to the vLLM private IP and the RDS endpoint from outside the VPC | times out | PASS: both timed out |

**Operational measurement** (check 2's request: 3 recipes, 11 items): model `Qwen/Qwen2.5-1.5B-Instruct`, 1,055 prompt tokens and 162 completion tokens, `latency_ms` = 32,218 (first `/v1/chat/completions` request sent to last response received). The browser-side round trip was 32,372 ms, so the app, database and network add about 0.15 s; almost all of the time is the model on CPU. Per-request lines: `sudo docker compose logs app | grep 'vllm request'`.

**Design decision: let vLLM batch, keep the app host small.** The hypothesis was that at 20 times the load the CPU-only vLLM host would saturate first, long before the app host or `db.t4g.micro`. A load test sent 20 list requests at once (one recipe each, `check_deployment.py --load 20`):

| | Result |
|---|---|
| Requests succeeded | 20 of 20 |
| Wall time for all 20 | 39.2 s |
| Per request (min / median / max) | 37.7 s / 39.1 s / 39.2 s |
| Peak CPU, vLLM host (m7i-flex.large, 2 vCPUs) | 54.7% |
| Peak CPU, app host (t3.micro) | 4.9% |
| Peak CPU, database (db.t4g.micro) | 5.3% |

CloudWatch figures are the maximum of 5-minute averages over the test window. The hypothesis held: the app host and the database stayed near idle, and the vLLM host did all the work. Its 54.7% is one of the two vCPUs fully busy, because vLLM's CPU backend reserves one core and runs the model on the other (its startup log shows `core ids=[1]`). Twenty one-recipe lists sent at once all finished in 39.2 s, only about 7 s longer than a single three-recipe list took on its own (32.2 s in check 2), because vLLM batched the 20 requests together instead of running them one after another. That is why the app sends one request per recipe in parallel instead of queuing them, and why scaling this design means a larger or second vLLM host, not a larger app host or database.

**Known limitation: no HTTPS.** The app is served over plain HTTP on the app host's public IP, so passwords and the session cookie travel unencrypted between the browser and the server. The cookie is `HttpOnly` and `SameSite=Lax`, but it is only marked `Secure` when `COOKIE_SECURE=true`, which needs HTTPS. The AWS way to add domain in R53 and attach to ALB will incur costs, so the prototype leaves it out. A free way to add it: point a free hostname at the public IP (for example `<ip>.sslip.io` or a DuckDNS name), run Caddy in front of the app so it gets a Let's Encrypt certificate and redirects HTTP to HTTPS, open port 443 in the app security group, and set `COOKIE_SECURE=true`. AWS Certificate Manager certificates only attach to a load balancer or CloudFront, which would add cost to an otherwise free-tier design.

---

## 6. Deliverables checklist (from the assignment)

- [x] README proposal: user, problem, example, cloud resources and why
- [x] Architecture sketch with component locations and reachable endpoints
- [x] Infrastructure as code (CloudFormation)
- [x] Web frontend, FastAPI backend, PostgreSQL schema
- [x] Admin bootstrap command (`python -m app.create_admin`)
- [x] Server-enforced admin role, sessions, logout, ownership checks
- [x] vLLM integration via the OpenAI-compatible endpoint
- [x] Deployment checks and latency measurement recorded above
- [x] Design-decision write-up with evidence
- [ ] Five-minute video
- [x] Repo public, or `RichardKelley` added as a collaborator

---

## 7. AI use disclosure

This project uses AI tools during development. Claude (Anthropic) helped draft this README draw the architecture diagram in Lucidchart, write the CloudFormation templates, and write the FastAPI application, its tests and the deployment check script. Claude also produced three UI design options, from which I picked the "aisle signs" design. All AI-generated content is reviewed, tested on the deployed system, and edited by the author.
