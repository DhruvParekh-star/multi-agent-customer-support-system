# NovaMart — Multi-Agent Customer Support System

A cloud-native, multi-agent customer support application built with **Amazon Bedrock AgentCore, Strands Agents SDK, and Python**. NovaMart is a fictional e-commerce store whose specialist agents collaborate to retrieve order information, answer policy questions, assess returns, and compose customer-facing responses.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/Cloud-AWS-FF9900?logo=amazonwebservices&logoColor=white)
![AgentCore](https://img.shields.io/badge/AgentCore-Runtime-232F3E)
![RAG](https://img.shields.io/badge/RAG-Parallel%20Retrieval-7C3AED)
![Tests](https://img.shields.io/badge/Project%20Evaluation-120%2F120-success)

> Completed as the capstone project for the **Udacity AWS Agent Engineer program**. The final implementation was deployed to AWS and achieved 120/120 in the provided automated evaluation after the reviewer-requested temperature correction.

## Contents

- [Project overview](#project-overview)
- [Architecture](#architecture)
- [Agent roles](#agent-roles)
- [Request workflows](#request-workflows)
- [Knowledge bases and shared state](#knowledge-bases-and-shared-state)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Deployment and usage](#deployment-and-usage)
- [Testing and observability](#testing-and-observability)
- [Security and limitations](#security-and-limitations)
- [Cleanup](#cleanup)
- [Acknowledgements](#acknowledgements)

## Project overview

Traditional customer support chatbots often rely on a single model for every task. This project separates responsibilities into specialized agents, each with a focused prompt, a small set of tools, and a suitable foundation model.

### Features

- **Intelligent routing:** an orchestrator delegates requests according to customer intent.
- **Order and account lookup:** read customer tiers, order status, and order history from DynamoDB.
- **Return management:** verify eligibility in Python and initiate returns using conditional database updates.
- **Parallel multi-agent RAG:** query three domain-specific knowledge bases concurrently, deduplicate results, rank passages, and preserve source references.
- **Shared workflow state:** coordinate agent findings through DynamoDB and optimistic locking.
- **Guardrails:** configure content filtering, sensitive-information protection, denied topics, and profanity filtering.
- **Cloud deployment:** host the agent graph on AgentCore Runtime using CodeZip and AWS CDK.
- **Observability:** publish application logs and distributed request traces to CloudWatch and X-Ray.

## Architecture

```mermaid
flowchart TD
    U[Customer request] --> RT[AgentCore Runtime]
    RT --> O[OrchestratorAgent]
    O --> I[InventoryAgent]
    O --> P[PolicyAgent]
    O --> R[RefundAgent]
    O --> C[CommunicationAgent]
    I --> DB[(Orders and Customers)]
    R --> DB
    O <--> W[(DynamoDB WorkflowState)]
    R --> W
    C --> W
    P --> RR[Returns Retriever]
    P --> SR[Shipping Retriever]
    P --> WR[Warranty Retriever]
    RR --> RK[Returns KB]
    SR --> SK[Shipping KB]
    WR --> WK[Warranty KB]
    RK --> V[(S3 Vectors)]
    SK --> V
    WK --> V
    D[(S3 policy documents)] --> E[Titan Text Embeddings V2]
    E --> V
    C --> A[Final customer response]
    O -. traces and logs .-> OBS[CloudWatch and X-Ray]
```

Bedrock Guardrails are attached to model invocations, including the nested policy retrievers. AgentCore Memory is provisioned with a session-summary strategy; conversation-event integration is a separate enhancement.

The original starter architecture reference is available in [architecture-overview.png](starter/diagrams/architecture-overview.png), and the agent/tool reference is available in [agents-and-tools-reference.png](starter/diagrams/agents-and-tools-reference.png).

## Agent roles

| Agent | Model | Temperature | Responsibilities |
| --- | --- | ---: | --- |
| OrchestratorAgent | Claude Haiku 4.5 | 0.0 | Session initialization, routing, and state updates |
| InventoryAgent | Claude Sonnet 4.5 | 0.1 | Order status, customer tier, and order history |
| RefundAgent | Claude Sonnet 4.5 | 0.1 | Return eligibility and conditional return initiation |
| PolicyAgent | Claude Sonnet 4.5 | 0.2 | Coordinate parallel policy retrieval and synthesize evidence |
| CommunicationAgent | Claude Sonnet 4.5 | 0.3 | Compose the final customer-facing response |
| ReturnsPolicyRetrieverAgent | Claude Sonnet 4.5 | 0.0 | Retrieve returns and refund policies |
| ShippingPolicyRetrieverAgent | Claude Sonnet 4.5 | 0.0 | Retrieve shipping and delivery policies |
| WarrantyPolicyRetrieverAgent | Claude Sonnet 4.5 | 0.0 | Retrieve warranty and protection policies |

The five primary agents expose 12 tools in total. PolicyAgent creates three additional retriever agents, each with its own knowledge-base retrieval tool.

## Request workflows

| Sample request | Intended routing |
| --- | --- |
| “I want to return order ORD-27176.” | Inventory → Refund → Communication |
| “What is the return policy for premium customers?” | Policy → Communication |
| “What is my customer tier?” | Inventory → Communication |
| “How much are 5 items at $29.99 with 10% off?” | Orchestrator calculation → Communication |

Each workflow initializes a session before routing. CommunicationAgent is intended to be the final specialist, and its response is persisted to shared state.

### Parallel retrieval

```mermaid
flowchart LR
    Q[Policy question] --> P[PolicyAgent]
    P --> T[ThreadPoolExecutor: 3 workers]
    T --> R[Returns KB]
    T --> S[Shipping KB]
    T --> W[Warranty KB]
    R --> M[Merge and rank]
    S --> M
    W --> M
    M --> A[Grounded findings]
```

Each search creates independent retrievers, requests up to three passages per KB, and collects results using `as_completed()`. Identical normalized passages are merged while retaining their source references and highest relevance score.

## Knowledge bases and shared state

### Domain-specific RAG

The existing CloudFormation stack provisions one S3 document bucket, one S3 Vectors bucket, and three vector indexes.

| Knowledge base | S3 document prefix | Vector index |
| --- | --- | --- |
| Returns | `policies/returns/` | `returns-policy-index` |
| Shipping | `policies/shipping/` | `shipping-policy-index` |
| Warranty | `policies/warranty/` | `warranty-policy-index` |

Embedding model: `amazon.titan-embed-text-v2:0` · 1024 dimensions · float32 · cosine similarity.

### DynamoDB schema

| Table | Partition key | Sort key | Purpose |
| --- | --- | --- | --- |
| Customers | `customer_id` | — | Account information and customer tier |
| Orders | `customer_id` | `order_id` | Order records and return status |
| WorkflowState | `session_id` | — | Agent findings, customer ownership, version, and TTL |

WorkflowState uses conditional version updates (optimistic locking) and a 24-hour TTL. Return initiation uses a conditional update to prevent duplicate requests. Standard and Premium customers have 30-day and 60-day return windows respectively; the sample dataset uses order dates as a conservative fallback when actual delivery dates are unavailable.

## Technology stack

| Layer | Technology |
| --- | --- |
| Application | Python, Strands Agents SDK, boto3, botocore, python-dotenv |
| Reasoning | Claude Haiku 4.5 and Claude Sonnet 4.5 via Amazon Bedrock |
| Hosting | Amazon Bedrock AgentCore Runtime, HTTP, Python 3.12 ARM64 |
| Retrieval | Bedrock Knowledge Bases, Titan Text Embeddings V2, Amazon S3 Vectors |
| Persistence | Amazon DynamoDB, Amazon S3 |
| Memory resource | AgentCore Memory, Session Summary strategy, seven-day event retention |
| Safety | Bedrock Guardrails, AWS IAM |
| Monitoring | Amazon CloudWatch, AWS X-Ray, Transaction Search |
| Infrastructure | AWS CloudFormation, AWS CDK, TypeScript |
| Testing | Python unittest and the provided project grading suite |

## Project structure

```text
.
├── README.md
└── starter/
    ├── README.md                       # Original detailed assignment guide
    ├── config.py
    ├── requirements.txt
    ├── .env.example
    ├── src/
    │   ├── agent_orchestrator.py       # Main application and deployment pipeline
    │   ├── agent_observability.py      # Logs, traces, transaction search
    │   ├── agent_utils.py              # Terminal output and trace display
    │   ├── agentcore_cli.py            # Runtime packaging and deployment
    │   ├── bedrock_kb_retrieval.py     # Knowledge base retrieval helper
    │   └── demo.py
    ├── infrastructure/
    │   ├── starter_stack.yaml
    │   ├── seed_data.py
    │   └── cleanup.py
    ├── agentcore/
    │   ├── agentcore.json
    │   ├── aws-targets.json
    │   └── cdk/
    ├── diagrams/
    └── tests/
        └── test_agent.py
```

## Getting started

### Prerequisites

- Python 3.12 recommended to match the deployed runtime.
- Node.js 20+, npm, and uv.
- AWS CLI and an authorized AWS account with the required Bedrock, AgentCore, IAM, DynamoDB, S3, S3 Vectors, CloudFormation, CloudWatch, and X-Ray permissions.
- Access to the configured Bedrock models in `us-east-1`.
- AgentCore CLI **0.30.0** and `@aws/agentcore-cdk@0.1.0-alpha.53`, the versions used successfully for this project.

### Local environment (Windows PowerShell)

```powershell
cd starter
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm install -g @aws/agentcore@0.30.0
agentcore --version
Copy-Item .env.example .env
Copy-Item agentcore/agentcore.example.json agentcore/agentcore.json
aws sts get-caller-identity
```

For a fresh clone, create the AgentCore deployment target from your active AWS account in the same PowerShell session.

```powershell
$accountId = aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0 -or $accountId -notmatch '^\d{12}$') { throw 'Sign in to the intended AWS account first.' }
$targetJson = ConvertTo-Json -InputObject @(@{ name = 'default'; account = $accountId; region = 'us-east-1' })
[IO.File]::WriteAllText((Join-Path $PWD 'agentcore/aws-targets.json'), $targetJson)
```

Use your own authorized AWS credentials through the AWS CLI or environment. Never commit them.

### Deploy the foundation infrastructure

```powershell
aws cloudformation deploy `
    --template-file infrastructure/starter_stack.yaml `
    --stack-name udacity-agentcore `
    --parameter-overrides ProjectName=udacity-agentcore `
    --capabilities CAPABILITY_NAMED_IAM `
    --region us-east-1
```

Review the template and IAM permissions before deploying. If the resources already exist, inspect the stack before creating or updating them.

After successful creation, seed the fictional customer/order records and policy documents once:

```powershell
python infrastructure/seed_data.py
python config.py
```

The seed script overwrites matching mock records; do not rerun it unintentionally after refund tests.

### Configure the knowledge bases

In Amazon Bedrock, create three **self-managed unstructured vector-store knowledge bases** using the existing S3 Vectors indexes listed above. Use each matching S3 prefix and synchronize the data source.

Populate your local `.env` with the actual resource IDs:

```dotenv
AWS_REGION=us-east-1
PROJECT_NAME=udacity-agentcore
RETURNS_KB_ID=
SHIPPING_KB_ID=
WARRANTY_KB_ID=
AGENTCORE_RUNTIME_ARN=
GUARDRAIL_ID=
GUARDRAIL_VERSION=
```

The runtime and guardrail values are populated after deployment. For the full original setup instructions, see [starter/README.md](starter/README.md).

## Deployment and usage

Run commands from `starter/`. Do not invoke the raw AgentCore deployment command before the Python staging and configuration pipeline has run.

```powershell
python src/agent_orchestrator.py deploy
```

The pipeline creates and validates the versioned guardrail, stages the code package, deploys AgentCore Runtime, provisions or reuses Memory, and configures observability. The optional Lambda-backed gateway is skipped when no Lambda tool functions are configured.

Copy the returned runtime ARN, guardrail ID, and numbered guardrail version into your local `.env`.

| Command | Purpose |
| --- | --- |
| `python src/agent_orchestrator.py chat` | Interactive local customer-support session |
| `python src/agent_orchestrator.py invoke "What is the return policy for premium customers?"` | Invoke the deployed runtime |
| `python src/agent_orchestrator.py test` | Run the three supplied live scenarios |
| `python src/demo.py` | Demonstrate a mock return request locally |
| `agentcore status` | Inspect deployed resources |

Live scenarios invoke AWS services and may incur charges. A return request may update a seeded order.

### Deployment troubleshooting

The tested CLI version is pinned because newer major versions may reject the starter wrapper's `deploy -y` argument or upgrade CDK dependencies. If a newer CLI already changed the managed dependency, restore the original compatible version:

```powershell
cd agentcore/cdk
npm install --save-exact @aws/agentcore-cdk@0.1.0-alpha.53
cd ../..
```

Review npm audit warnings before production use. Avoid forced dependency upgrades without checking compatibility.

## Testing and observability

```powershell
python tests/test_agent.py task2
python tests/test_agent.py all
```

The full evaluation requires configured, active AWS resources and valid credentials.

| Evaluation area | Achieved score |
| --- | ---: |
| Multi-agent orchestration | 40/40 |
| Runtime and guardrails | 20/20 |
| Memory configuration | 15/15 |
| Knowledge bases | 25/25 |
| Observability | 20/20 |
| **Total** | **120/120** |

These results reflect the completed educational project, not a claim of production performance or security certification.

CloudWatch INFO logs and X-Ray traces provide visibility into tool calls, agent routing, and knowledge-base operations. The assignment uses 100% sampling for development; production sampling and retention should be selected according to operational requirements and cost.

To inspect the trace graph, execute the live scenarios and open **CloudWatch → Application Signals → Trace Map** in the AWS Console. Allow time for trace indexing.

## Security and limitations

- The return tool creates a **return request record**, not a real payment refund or shipping label.
- Customer IDs in the educational request interface are not authenticated identities. Production use requires identity verification and authorization for every data access.
- AgentCore Memory is provisioned and validated, but the application does not yet explicitly record conversation events or retrieve long-term summaries.
- Prompt instructions and model guardrails are not substitutes for deterministic authorization, validation, and data isolation.
- Review IAM permissions, session concurrency, sensitive log data, dependency vulnerabilities, and error handling before production deployment.

### Before publishing to GitHub

Publish only code and assets you have permission to redistribute. Do not upload your populated `.env`, AWS credentials, submission ZIPs, virtual environments, caches, generated packages, or unredacted screenshots containing account/resource identifiers.

The deployed `starter/agentcore/agentcore.json` and `starter/agentcore/aws-targets.json` may include account-specific role ARNs, knowledge base IDs, guardrail IDs, and deployment targets. Sanitize those files in a public repository copy, retaining only the portable runtime settings and empty deployment targets. Keep `.env.example` as the public configuration template.

## Cleanup

When the deployment is no longer needed, review the supplied cleanup script in dry-run mode:

```powershell
python infrastructure/cleanup.py
```

Only after confirming the intended resources, run:

```powershell
python infrastructure/cleanup.py --yes
```

Cleanup deletes project AWS resources and data. Preserve any required evidence and verify that the resources are gone afterward.

## Acknowledgements

Developed by **Dhruv Parekh** as part of the Udacity AWS Agent Engineer program. Thanks to Udacity, AWS, the instructors, and project reviewers for the learning resources, starter infrastructure, and constructive feedback.

The original starter materials and their licensing terms remain subject to their respective owners. This README does not assert a new license for those materials.
