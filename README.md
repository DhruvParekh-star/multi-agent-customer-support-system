# NovaMart --- Multi-Agent Customer Support System

A cloud-native customer support application built with **Amazon Bedrock
AgentCore, Strands Agents SDK, and Python**. NovaMart is a fictional
e-commerce store where specialist agents work together to look up
orders, answer policy questions, assess return eligibility, and prepare
customer-facing responses.

![Python
3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/Cloud-AWS-FF9900?logo=amazonwebservices&logoColor=white)
![AgentCore](https://img.shields.io/badge/AgentCore-Runtime-232F3E)
![RAG](https://img.shields.io/badge/RAG-Parallel%20Retrieval-7C3AED)
![Evaluation](https://img.shields.io/badge/Evaluation-120%2F120-success)

> Completed as the capstone project for the **Udacity AWS Agent Engineer
> program**. The application was deployed to AWS and achieved
> **120/120** in the provided automated evaluation.

## Contents

-   [Overview](#overview)
-   [Key features](#key-features)
-   [Architecture](#architecture)
-   [Agents and request workflows](#agents-and-request-workflows)
-   [Knowledge bases and data
    storage](#knowledge-bases-and-data-storage)
-   [Technology stack](#technology-stack)
-   [Project structure](#project-structure)
-   [Getting started](#getting-started)
-   [Deployment and usage](#deployment-and-usage)
-   [Testing and evaluation](#testing-and-evaluation)
-   [Security and limitations](#security-and-limitations)
-   [Cleanup](#cleanup)
-   [Documentation](#documentation)
-   [Acknowledgements](#acknowledgements)

## Overview

Traditional support chatbots often use one model to handle every
request. NovaMart takes a multi-agent approach: an orchestrator routes
each request to specialist agents, each with a focused role, prompt, and
set of tools.

The system supports order lookups, return requests, policy retrieval,
and customer-response generation. It uses DynamoDB for customer, order,
and workflow data, and retrieves policy information from three
domain-specific knowledge bases.

## Key features

-   **Multi-agent orchestration:** routes requests to specialist agents
    based on customer intent.
-   **Order and customer lookup:** retrieves customer tiers, order
    status, and order history from DynamoDB.
-   **Return eligibility:** checks return rules in Python and initiates
    return requests through conditional database updates.
-   **Parallel RAG retrieval:** searches returns, shipping, and warranty
    knowledge bases concurrently, then merges and ranks the results.
-   **Shared workflow state:** coordinates agent findings through
    DynamoDB with optimistic locking.
-   **Guardrails:** applies content filtering, sensitive-information
    protection, denied-topic controls, and profanity filtering.
-   **AWS deployment:** deploys the agent application to AgentCore
    Runtime using the project's CodeZip and AWS CDK workflow.
-   **Observability:** sends application logs and distributed traces to
    CloudWatch and AWS X-Ray.

## Architecture

``` mermaid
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

Bedrock Guardrails are attached to model invocations, including the
nested policy retrievers. AgentCore Memory is provisioned with a
session-summary strategy. The application does not yet explicitly
integrate conversation-event recording and long-term summary retrieval.

The repository also includes the starter architecture and agent/tool
reference diagrams:

-   [`architecture-overview.png`](starter/diagrams/architecture-overview.png)
-   [`agents-and-tools-reference.png`](starter/diagrams/agents-and-tools-reference.png)

## Agents and request workflows

### Agent responsibilities

  ---------------------------------------------------------------------------------------
  Agent                          Model                      Temperature Responsibility
  ------------------------------ ---------------- --------------------- -----------------
  OrchestratorAgent              Claude Haiku 4.5                   0.0 Session
                                                                        initialization,
                                                                        routing, and
                                                                        state updates

  InventoryAgent                 Claude Sonnet                      0.1 Order status,
                                 4.5                                    customer tier,
                                                                        and order history

  RefundAgent                    Claude Sonnet                      0.1 Return
                                 4.5                                    eligibility and
                                                                        conditional
                                                                        return initiation

  PolicyAgent                    Claude Sonnet                      0.2 Coordinates
                                 4.5                                    parallel policy
                                                                        retrieval and
                                                                        synthesizes
                                                                        evidence

  CommunicationAgent             Claude Sonnet                      0.3 Prepares the
                                 4.5                                    final
                                                                        customer-facing
                                                                        response

  ReturnsPolicyRetrieverAgent    Claude Sonnet                      0.0 Retrieves returns
                                 4.5                                    and refund
                                                                        policies

  ShippingPolicyRetrieverAgent   Claude Sonnet                      0.0 Retrieves
                                 4.5                                    shipping and
                                                                        delivery policies

  WarrantyPolicyRetrieverAgent   Claude Sonnet                      0.0 Retrieves
                                 4.5                                    warranty and
                                                                        protection
                                                                        policies
  ---------------------------------------------------------------------------------------

The five primary agents expose 12 tools in total. PolicyAgent creates
three additional retriever agents, each with its own knowledge-base
retrieval tool.

### Example request flows

  -----------------------------------------------------------------------
  Customer request                    Intended routing
  ----------------------------------- -----------------------------------
  "I want to return order ORD-27176." Inventory → Refund → Communication

  "What is the return policy for      Policy → Communication
  premium customers?"                 

  "What is my customer tier?"         Inventory → Communication

  "How much are 5 items at \$29.99    Orchestrator calculation →
  with 10% off?"                      Communication
  -----------------------------------------------------------------------

Each workflow initializes a session before routing. CommunicationAgent
is intended to be the final specialist, and its response is persisted to
shared state.

### Parallel policy retrieval

PolicyAgent queries the returns, shipping, and warranty knowledge bases
concurrently using a `ThreadPoolExecutor` with three workers. Each
search requests up to three passages per knowledge base. Results are
collected with `as_completed()`, then normalized, deduplicated, and
ranked while retaining source references and the highest relevance
score.

``` mermaid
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

## Knowledge bases and data storage

### Domain-specific knowledge bases

The CloudFormation stack provisions an S3 document bucket, an S3 Vectors
bucket, and three vector indexes.

  Knowledge base   S3 document prefix     Vector index
  ---------------- ---------------------- -------------------------
  Returns          `policies/returns/`    `returns-policy-index`
  Shipping         `policies/shipping/`   `shipping-policy-index`
  Warranty         `policies/warranty/`   `warranty-policy-index`

**Embedding model:** `amazon.titan-embed-text-v2:0`\
**Configuration:** 1024 dimensions, float32, cosine similarity.

### DynamoDB tables

  -----------------------------------------------------------------------
  Table             Partition key     Sort key          Purpose
  ----------------- ----------------- ----------------- -----------------
  Customers         `customer_id`     ---               Customer account
                                                        information and
                                                        tier

  Orders            `customer_id`     `order_id`        Order records and
                                                        return status

  WorkflowState     `session_id`      ---               Agent findings,
                                                        customer
                                                        ownership,
                                                        version, and TTL
  -----------------------------------------------------------------------

WorkflowState uses conditional version updates (optimistic locking) and
a 24-hour TTL. Return initiation also uses a conditional update to help
prevent duplicate requests.

Standard and Premium customers have 30-day and 60-day return windows,
respectively. In the sample dataset, order dates are used as a
conservative fallback when actual delivery dates are unavailable.

## Technology stack

  -----------------------------------------------------------------------
  Layer                               Technologies
  ----------------------------------- -----------------------------------
  Application                         Python, Strands Agents SDK, boto3,
                                      botocore, python-dotenv

  Foundation models                   Claude Haiku 4.5 and Claude Sonnet
                                      4.5 via Amazon Bedrock

  Runtime                             Amazon Bedrock AgentCore Runtime,
                                      HTTP, Python 3.12 ARM64

  Retrieval                           Bedrock Knowledge Bases, Titan Text
                                      Embeddings V2, Amazon S3 Vectors

  Storage                             Amazon DynamoDB, Amazon S3

  Memory                              AgentCore Memory, Session Summary
                                      strategy, seven-day event retention

  Safety                              Bedrock Guardrails, AWS IAM

  Monitoring                          Amazon CloudWatch, AWS X-Ray,
                                      Transaction Search

  Infrastructure                      AWS CloudFormation, AWS CDK,
                                      TypeScript

  Testing                             Python `unittest` and the provided
                                      project grading suite
  -----------------------------------------------------------------------

## Project structure

``` text
.
├── README.md
└── starter/
    ├── README.md
    ├── config.py
    ├── requirements.txt
    ├── .env.example
    ├── src/
    │   ├── agent_orchestrator.py
    │   ├── agent_observability.py
    │   ├── agent_utils.py
    │   ├── agentcore_cli.py
    │   ├── bedrock_kb_retrieval.py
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

The application and deployment workflow are primarily under
`starter/src/` and `starter/infrastructure/`. The `starter/README.md`
contains the original, more detailed assignment and setup guidance.

## Getting started

### Prerequisites

-   Python 3.12 (recommended to match the deployed runtime).
-   Node.js 20+, npm, and `uv`.
-   AWS CLI and an authorized AWS account with the required Bedrock,
    AgentCore, IAM, DynamoDB, S3, S3 Vectors, CloudFormation,
    CloudWatch, and X-Ray permissions.
-   Access to the configured Bedrock models in `us-east-1`.
-   AgentCore CLI **0.30.0** and
    \`@aws/agentcore-cdk@0.1.0-alpha.53\*\*, the versions used
    successfully for this project.

### Set up the local environment

The following commands use Windows PowerShell. Run them from the
repository root:

``` powershell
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

For a fresh clone, create the AgentCore deployment target using the AWS
account active in your CLI session:

``` powershell
$accountId = aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0 -or $accountId -notmatch '^\d{12}$') { throw 'Sign in to the intended AWS account first.' }
$targetJson = ConvertTo-Json -InputObject @(@{ name = 'default'; account = $accountId; region = 'us-east-1' })
[IO.File]::WriteAllText((Join-Path $PWD 'agentcore/aws-targets.json'), $targetJson)
```

Use your own authorized AWS credentials through the AWS CLI or
environment variables. **Never commit credentials or a populated `.env`
file.**

### Deploy the foundation infrastructure

Review the CloudFormation template and its IAM permissions before
deployment. Run the following from `starter/`:

``` powershell
aws cloudformation deploy `
    --template-file infrastructure/starter_stack.yaml `
    --stack-name udacity-agentcore `
    --parameter-overrides ProjectName=udacity-agentcore `
    --capabilities CAPABILITY_NAMED_IAM `
    --region us-east-1
```

After the stack is created, seed the sample customer/order records and
policy documents:

``` powershell
python infrastructure/seed_data.py
python config.py
```

The seed script overwrites matching mock records. Avoid rerunning it
unintentionally after performing return tests.

### Configure the knowledge bases

In Amazon Bedrock, create three **self-managed unstructured vector-store
knowledge bases** using the S3 Vectors indexes listed above. Use the
matching S3 document prefixes and synchronize each data source.

Add the resulting resource IDs to your local `.env` file:

``` dotenv
AWS_REGION=us-east-1
PROJECT_NAME=udacity-agentcore
RETURNS_KB_ID=
SHIPPING_KB_ID=
WARRANTY_KB_ID=
AGENTCORE_RUNTIME_ARN=
GUARDRAIL_ID=
GUARDRAIL_VERSION=
```

The runtime ARN and guardrail values are populated after deployment. See
[`starter/README.md`](starter/README.md) for the original detailed setup
instructions.

## Deployment and usage

Run commands from `starter/`. Use the Python deployment pipeline rather
than invoking the raw AgentCore deployment command before staging and
configuration have completed.

### Deploy

``` powershell
python src/agent_orchestrator.py deploy
```

The pipeline creates and validates the versioned guardrail, stages the
code package, deploys AgentCore Runtime, provisions or reuses Memory,
and configures observability. The optional Lambda-backed gateway is
skipped when no Lambda tool functions are configured.

After deployment, copy the returned runtime ARN, guardrail ID, and
numbered guardrail version into your local `.env` file.

### Run the application

  ----------------------------------------------------------------------------------------------------------------------------------
  Command                                                                                        Purpose
  ---------------------------------------------------------------------------------------------- -----------------------------------
  `python src/agent_orchestrator.py chat`                                                        Start an interactive local support
                                                                                                 session

  `python src/agent_orchestrator.py invoke "What is the return policy for premium customers?"`   Invoke the deployed runtime

  `python src/agent_orchestrator.py test`                                                        Run the three supplied live
                                                                                                 scenarios

  `python src/demo.py`                                                                           Demonstrate a mock return request
                                                                                                 locally

  `agentcore status`                                                                             Inspect deployed resources
  ----------------------------------------------------------------------------------------------------------------------------------

Live scenarios call AWS services and may incur charges. A return request
can update a seeded order.

## Testing and evaluation

Run the supplied tests from `starter/`:

``` powershell
python tests/test_agent.py task2
python tests/test_agent.py all
```

The full evaluation requires configured, active AWS resources and valid
credentials.

### Automated evaluation results

`<badge color="success">`{=html}120/120 achieved`</badge>`{=html}

  Evaluation area                     Score
  --------------------------- -------------
  Multi-agent orchestration           40/40
  Runtime and guardrails              20/20
  Memory configuration                15/15
  Knowledge bases                     25/25
  Observability                       20/20
  **Total**                     **120/120**

These results are from the provided educational project evaluation. They
are not a claim of production performance or security certification.

### Observability

CloudWatch application logs and AWS X-Ray traces provide visibility into
tool calls, agent routing, and knowledge-base operations. The assignment
uses 100% sampling for development; production sampling and retention
should be chosen according to operational requirements and cost.

To inspect the trace graph, run the live scenarios and open **CloudWatch
→ Application Signals → Trace Map** in the AWS Console. Allow time for
trace indexing.

## Security and limitations

This project is an educational implementation, not a production-ready
customer support platform.

-   **Return processing:** the return tool creates a return request
    record. It does not issue a payment refund or generate a shipping
    label.
-   **Customer identity:** customer IDs supplied through the educational
    request interface are not authenticated identities. A production
    application needs identity verification and authorization for every
    data access.
-   **AgentCore Memory:** Memory is provisioned and validated, but the
    application does not yet explicitly record conversation events or
    retrieve long-term summaries.
-   **Guardrails:** prompt instructions and model guardrails do not
    replace deterministic authorization, input validation, or data
    isolation.
-   **Production hardening:** review IAM permissions, session
    concurrency, sensitive information in logs, dependency
    vulnerabilities, and error handling before production use.

### Before publishing to GitHub

Only publish code and assets you have permission to redistribute. Do not
commit:

-   Populated `.env` files or AWS credentials.
-   Submission ZIP files, virtual environments, caches, or generated
    deployment packages.
-   Unredacted screenshots containing account or resource identifiers.

The deployed `starter/agentcore/agentcore.json` and
`starter/agentcore/aws-targets.json` may contain account-specific role
ARNs, knowledge-base IDs, guardrail IDs, or deployment targets. Sanitize
these files in the public repository copy, keeping only portable runtime
settings and empty deployment targets. Use `.env.example` as the public
configuration template.

## Cleanup

When you no longer need the deployment, review the cleanup script in
dry-run mode:

``` powershell
python infrastructure/cleanup.py
```

After confirming that the listed resources are the ones you intend to
remove, run:

``` powershell
python infrastructure/cleanup.py --yes
```

Cleanup deletes project AWS resources and data. Preserve any required
project evidence first, and verify that the resources have been removed.

## Documentation

For detailed setup, AWS configuration, deployment,
testing, troubleshooting, and cleanup instructions,
see the [Technical Documentation](starter/README.md).

## Acknowledgements

Built by **Dhruv Parekh** as the capstone project for the Udacity AWS
Agent Engineer program. Thanks to Udacity, AWS, the instructors, and
project reviewers for the learning resources, starter infrastructure,
and feedback.

The original starter materials remain subject to their respective
owners' licensing terms. This repository does not claim to assign a new
license to those materials.
