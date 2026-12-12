# Grocery List Builder

Paste a week of recipes and get one merged grocery list, grouped by store aisle and saved to your account. It runs on AWS, with a private vLLM server hosting a small open-weight model and a PostgreSQL database for accounts and saved lists.

Final project for CSC/DA/AI 410/510, Fall 2026.

> **Status:** planning + infrastructure. The CloudFormation templates in `infra/` are written; the FastAPI app (`app/`) is the next step. Sections marked _TODO_ are filled in as the prototype is built and tested.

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
2. The app sends the text to the model with a prompt that asks for JSON: each ingredient normalized, quantities merged, and an aisle assigned.
3. The app shows the result:

   | Aisle | Item | Qty | From |
   |---|---|---|---|
   | Produce | Garlic | 5 cloves | stir-fry, pasta |
   | Produce | Red bell pepper | 2 | stir-fry, burritos |
   | Produce | Onion | 1 | pasta |
   | Meat | Chicken breast | 1 lb | stir-fry |
   | Dairy & eggs | Eggs | 6 | burritos |
   | Dairy & eggs | Shredded cheddar | 1 cup | burritos |
   | Pasta, rice & grains | Spaghetti | 8 oz | pasta |
   | Pasta, rice & grains | Rice | 1 cup | stir-fry |
   | Canned goods | Crushed tomatoes | 1 can | pasta |
   | International | Soy sauce | 1 tbsp | stir-fry |
   | Bakery | Tortillas | 4 | burritos |

4. The user edits anything that looks wrong, names the list "Week of Dec 14", and saves it. Next week they sign in, open it, and shop aisle by aisle.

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

### Planned data model

- `users(id, username UNIQUE, password_hash, role CHECK (role IN ('admin','user')), created_at)`
- `sessions(id, user_id → users ON DELETE CASCADE, token_hash, created_at, expires_at)`. Server-side sessions mean deleting a user immediately kills their existing sessions.
- `grocery_lists(id, owner_id → users ON DELETE CASCADE, title, recipes_text, items JSONB, model_name, latency_ms, created_at)`

### Planned API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET/POST | `/login` | none | Username + password sign-in (bcrypt/argon2 hash check) |
| POST | `/logout` | session | Deletes the server-side session |
| POST | `/api/lists/generate` | session | Sends recipes to vLLM and returns the merged list |
| POST | `/api/lists` | session | Saves a list owned by the caller |
| GET | `/api/lists`, `/api/lists/{id}` | session | Lists or reads saved lists. Returns 404 unless `owner_id` = caller. |
| POST | `/api/admin/users` | session + **admin** | Creates a regular user |
| DELETE | `/api/admin/users/{id}` | session + **admin** | Deletes a user (cascades sessions and lists) |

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
app/                   FastAPI app, Dockerfile, docker-compose.yml   (TODO)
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
| compute | `MaxModelLen` / `KvCacheGiB` | `4096` / `2` |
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

### 4.3 Application _(TODO once `app/` exists)_
```bash
# on the app host (SSM session)
git clone https://github.com/Saivamsi0333/grocery-list-builder.git && cd grocery-list-builder/app
sudo docker compose --env-file /etc/grocery/app.env up -d --build
```
The app reads only ARNs from `/etc/grocery/app.env` and fetches the secret values at startup using the instance role.

### 4.4 Create the first admin (one-time)
```bash
sudo docker compose exec app python -m app.create_admin
# prompts for username + password; exits with a message if an admin already exists
```

### 4.5 Shut down (stop charges)
```bash
./infra/teardown.sh grocery us-east-1
```
This deletes compute, then database (no final snapshot), then network. Check the EC2, RDS and Elastic IP consoles afterwards. To pause instead of deleting, stop both EC2 instances. RDS can be stopped for up to 7 days.

### Expected cost
Within free-tier credits: EC2 `t3.micro` and `m7i-flex.large`, RDS `db.t4g.micro` with 20 GB, and about 30 GB of EBS. Small extra charges: Secrets Manager about $0.40 per secret per month (3 secrets) and the app host's public IPv4 address (about $3.60 per month).

---

## 5. Verification plan and results _(TODO: fill in from the deployed system)_

| # | Check | Expected | Result |
|---|---|---|---|
| 1 | Admin signs in and creates regular user `alice` | 201, user exists | |
| 2 | `alice` signs in from a separate browser session, generates and saves a list | list saved with `owner_id` = alice | |
| 3 | `alice` logs out, then submits recipes | 401, redirected to login | |
| 4 | Restart the app (`docker compose restart`), then `alice` signs in and opens the saved list | list returned | |
| 5 | `alice` calls `POST /api/admin/users` | 403, no row added | |
| 6 | Admin deletes `alice`. Her old session requests the list. | 401 | |
| 7 | Fresh login with `alice`'s credentials | fails | |
| 8 | `curl` to the vLLM private IP and the RDS endpoint from outside the VPC | times out | |

**Operational measurement:** for one traced request, record the model name, prompt and completion tokens, and the elapsed time from the app sending `/v1/chat/completions` to receiving the full response (logged as `latency_ms`). _TODO_

**Design decision:** _TODO._ Hypothesis to test: with 20 times the concurrent requests, the CPU-only vLLM host (2 vCPUs) will saturate first, long before the app host or `db.t4g.micro`. Measure this with a small concurrent load test.

---

## 6. Deliverables checklist (from the assignment)

- [x] README proposal: user, problem, example, cloud resources and why
- [x] Architecture sketch with component locations and reachable endpoints
- [x] Infrastructure as code (CloudFormation)
- [ ] Web frontend, FastAPI backend, PostgreSQL schema
- [ ] Admin bootstrap command (`python -m app.create_admin`)
- [ ] Server-enforced admin role, sessions, logout, ownership checks
- [ ] vLLM integration via the OpenAI-compatible endpoint
- [ ] Deployment checks and latency measurement recorded above
- [ ] Design-decision write-up with evidence
- [ ] Five-minute video
- [ ] Repo public, or `RichardKelley` added as a collaborator

---

## 7. AI use disclosure

This project uses AI tools during development. Claude (Anthropic) helped draft this README, design the AWS architecture, draw the architecture diagram in Lucidchart, and write the CloudFormation templates. All AI-generated content is reviewed, tested on the deployed system, and edited by the author. Further AI use will be listed here as the project continues.
