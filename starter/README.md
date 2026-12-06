# NovaMart — Multi-Agent Customer Support System

**Udacity – School of AI | Course 3.3 | Capstone Project 3.3**

NovaMart is a multi-agent customer support system built using the [Strands Agents SDK](https://github.com/strands-agents/sdk-python) and Amazon Bedrock AgentCore.

The system automatically routes customer support requests to specialized agents, retrieves relevant policy information through parallel multi-agent Retrieval-Augmented Generation (RAG), enforces safety guardrails, and maintains shared workflow state across agents.

The project also integrates Amazon DynamoDB, Amazon Bedrock Knowledge Bases, Amazon S3 Vectors, CloudWatch, and AWS X-Ray for data management, knowledge retrieval, deployment, and observability.

<img width="1140" height="824" alt="NovaMart architecture overview" src="diagrams/architecture-overview.png" />

---

## Architecture

```text
Customer Request
      |
OrchestratorAgent (Claude Haiku 4.5)
      |
   +--+----------------------+------------------+
   |                         |                  |
InventoryAgent           PolicyAgent        RefundAgent
(DynamoDB)              (Multi-Agent RAG)   (DynamoDB)
                             |
                 +-----------+-----------+
                 |           |           |
              Returns     Shipping     Warranty
              Retriever   Retriever    Retriever
                 |           |           |
                 +------ Run in Parallel-+
                             |
                       CommunicationAgent
                             |
                       Final Customer Response

Shared State: DynamoDB WorkflowStateTable
```

### Agent Responsibilities

| Agent | Model | Responsibility | Tools |
|---|---|---|---|
| **OrchestratorAgent** | Claude Haiku 4.5 | Routes requests and manages workflow state | `initialize_session`, `route_to_inventory_agent`, `route_to_policy_agent`, `route_to_refund_agent`, `route_to_communication_agent` |
| **InventoryAgent** | Claude Sonnet 4.5 | Retrieves order and customer information from DynamoDB | `check_order_status`, `get_customer_tier`, `list_customer_orders` |
| **PolicyAgent** | Claude Sonnet 4.5 | Coordinates parallel policy retrieval and synthesizes results | `search_all_policies` |
| **RefundAgent** | Claude Sonnet 4.5 | Evaluates return and refund eligibility | `get_inventory_context`, `initiate_refund` |
| **CommunicationAgent** | Claude Sonnet 4.5 | Composes the final customer-facing response | `get_full_workflow_context` |

The PolicyAgent coordinates three specialized policy retrievers:

- ReturnsPolicyRetriever
- ShippingPolicyRetriever
- WarrantyPolicyRetriever

<img width="1165" height="842" alt="Agents and tools reference" src="diagrams/agents-and-tools-reference.png" />

### Key Features

- **Multi-Agent Architecture:** Five specialized agents coordinate to handle customer requests.
- **Parallel Multi-Agent RAG:** Three policy retrievers execute concurrently using Python's `ThreadPoolExecutor`.
- **Shared Workflow State:** DynamoDB `WorkflowStateTable` uses optimistic locking and version-based conditional writes.
- **Enterprise Guardrails:** Amazon Bedrock Guardrails provide content filtering, PII protection, and topic restrictions.
- **Knowledge Retrieval:** Three Amazon Bedrock Knowledge Bases use Amazon S3 Vectors as their vector store.
- **Observability:** AWS X-Ray tracing and Amazon CloudWatch logging provide visibility into agent execution and tool calls.
- **AgentCore Memory:** Configured with a session-summary strategy.
- **Runtime Deployment:** The application is deployed using Amazon Bedrock AgentCore Runtime.

<img width="1164" height="803" alt="Request flow scenarios" src="diagrams/request-flow-scenarios.png" />

---

## Prerequisites

Before setting up the project, ensure you have:

- Python 3.12
- An AWS account with Amazon Bedrock access enabled in `us-east-1`
- AWS CLI configured with valid credentials
- Appropriate IAM permissions for:
  - Amazon Bedrock
  - Amazon Bedrock AgentCore
  - Amazon DynamoDB
  - Amazon S3 and S3 Vectors
  - AWS CloudFormation
  - Amazon CloudWatch
  - AWS X-Ray
  - IAM role creation and `iam:PassRole`
- Node.js 20 or later
- `uv` installed and available in your PATH
- The AgentCore CLI

Install the tested AgentCore CLI version:

```bash
npm install -g @aws/agentcore@0.30.0
agentcore --version
```

The project uses the AgentCore CLI package rather than the older Python `bedrock-agentcore-starter-toolkit`.

If the older toolkit is installed and conflicts with the CLI command, remove it:

```bash
pip uninstall bedrock-agentcore-starter-toolkit
```

The deployed AgentCore Runtime uses Python 3.12 on ARM64. The CLI uses `uv` to obtain compatible dependencies during deployment, so internet access is required.

---

## Project Setup

This section explains how to configure the project and prepare the AWS resources required for execution.

### 1. Install Dependencies

Navigate to the `starter/` directory and install the Python dependencies:

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create your local environment file:

```bash
cp .env.example .env
```

Verify the configuration:

```bash
python config.py
```

The configuration script displays the AWS resource names resolved from CloudFormation exports and environment variables.

Some values, such as Knowledge Base IDs and the AgentCore Runtime ARN, must be configured during the setup process.

### 3. Verify the AgentCore CLI

```bash
agentcore --version
agentcore validate
```

The validation command checks the AgentCore runtime configuration in `agentcore/agentcore.json`.

Use the tested CLI version `0.30.0` for compatibility with the deployment wrapper and CDK dependencies.

### 4. Deploy Foundation Infrastructure

The foundation infrastructure is defined in:

```text
infrastructure/starter_stack.yaml
```

Deploy the CloudFormation stack using the stack name:

```text
udacity-agentcore
```

Use the AWS region:

```text
us-east-1
```

The stack provisions the foundation resources, including:

- DynamoDB tables
- S3 policy-document bucket
- S3 Vectors bucket and indexes
- AgentCore execution IAM role
- CloudWatch log group

Ensure the CloudFormation stack reaches `CREATE_COMPLETE` before proceeding.

### 5. Seed Initial Data

Run:

```bash
python infrastructure/seed_data.py
```

This script populates:

- DynamoDB with four mock customers (`CUST-001` to `CUST-004`) and their orders.
- The S3 policy-document bucket with sample returns, shipping, and warranty policy documents.

The data is deterministic. Order IDs used by the demo and test scenarios, such as `ORD-27176`, are available in the seeded dataset.

---

## Project Structure

```text
starter/
│
├── config.py
├── requirements.txt
├── .env.example
├── README.md
│
├── agentcore/
│   ├── agentcore.json
│   ├── aws-targets.json
│   └── cdk/
│
├── src/
│   ├── agent_orchestrator.py
│   ├── agent_utils.py
│   ├── agent_observability.py
│   ├── agentcore_cli.py
│   ├── bedrock_kb_retrieval.py
│   └── demo.py
│
├── build/
│   └── runtime/
│
├── infrastructure/
│   ├── starter_stack.yaml
│   ├── seed_data.py
│   └── cleanup.py
│
└── tests/
    └── test_agent.py
```

### Important File Responsibilities

| File or Directory | Responsibility |
|---|---|
| `config.py` | Central AWS configuration, resource names, and environment-variable loading |
| `src/agent_orchestrator.py` | Multi-agent orchestration, agent tools, runtime entry point, and deployment commands |
| `src/agent_utils.py` | Terminal trace and visualization utilities |
| `src/agent_observability.py` | AWS X-Ray tracing and CloudWatch logging |
| `src/agentcore_cli.py` | AgentCore CLI staging and deployment wrapper |
| `src/bedrock_kb_retrieval.py` | Knowledge Base retrieval helper |
| `src/demo.py` | Local demonstration script |
| `agentcore/` | AgentCore CLI project and runtime configuration |
| `infrastructure/` | CloudFormation template, data seeding, and cleanup scripts |
| `tests/test_agent.py` | Automated evaluation suite |
| `build/runtime/` | Generated deployment package; created during deployment |

The deployment configuration and test files are shared dependencies. Review their relationships before changing configuration, deployment, or evaluation logic.

---

## Implementation Details

### 1. Multi-Agent Graph

The system implements five Strands Agents in an Orchestrator-to-Workers architecture.

#### InventoryAgent

Retrieves customer and order information from DynamoDB.

- Tools: `check_order_status`, `get_customer_tier`, `list_customer_orders`
- Model: Claude Sonnet 4.5
- Temperature: `0.1`

The Orders table uses a composite key consisting of `customer_id` and `order_id`.

#### RefundAgent

Evaluates return and refund eligibility based on customer information, order dates, and applicable policies.

- Tools: `get_inventory_context`, `initiate_refund`
- Model: Claude Sonnet 4.5
- Temperature: `0.1`

Return eligibility windows:

| Customer Tier | Return Window |
|---|---:|
| Standard | 30 days |
| Premium | 60 days |

The return operation creates a return request record. It does not initiate an actual payment refund or generate a shipping label.

#### PolicyAgent

Coordinates the three specialized policy retrievers.

```text
PolicyAgent
    |
    +-- ReturnsPolicyRetriever
    |       |
    |       +-- Returns Knowledge Base
    |
    +-- ShippingPolicyRetriever
    |       |
    |       +-- Shipping Knowledge Base
    |
    +-- WarrantyPolicyRetriever
            |
            +-- Warranty Knowledge Base
```

Implementation details:

- Uses `ThreadPoolExecutor` with three workers.
- Executes the three Knowledge Base retrieval operations in parallel.
- Merges and deduplicates retrieved results.
- Ranks the results by relevance.
- Preserves source references for grounded responses.

Model: Claude Sonnet 4.5

Temperature: `0.2`

#### CommunicationAgent

Creates the final customer-facing response using the accumulated workflow information.

- Tool: `get_full_workflow_context`
- Model: Claude Sonnet 4.5
- Temperature: `0.3`

#### OrchestratorAgent

Routes customer requests to the appropriate specialist agents and manages the shared workflow state.

- Tools:
  - `initialize_session`
  - `route_to_inventory_agent`
  - `route_to_policy_agent`
  - `route_to_refund_agent`
  - `route_to_communication_agent`
- Model: Claude Haiku 4.5
- Temperature: `0.0`

The routing logic follows these rules:

| Request Type | Routing |
|---|---|
| Every request | Initialize the session first |
| Order status, return, or refund | InventoryAgent, then RefundAgent |
| Policy questions | PolicyAgent |
| Customer tier or account questions | InventoryAgent |
| Mathematical calculations | Calculate without invoking Inventory, Policy, or Refund agents |
| Final response | CommunicationAgent is always invoked last |

The OrchestratorAgent does not compose the final customer-facing response itself. It delegates that responsibility to the CommunicationAgent.

### 2. AgentCore Runtime and Guardrails

The application uses Amazon Bedrock AgentCore Runtime for deployment.

The implementation includes:

#### Bedrock Guardrails

The guardrail configuration includes:

- Content filtering for sexual content, violence, hate, insults, and misconduct.
- PII protection for email addresses, phone numbers, credit cards, and Social Security numbers.
- Topic restrictions for competitor products, pricing negotiations, and legal threats.
- Profanity filtering.
- Versioned guardrail configuration.

The implementation uses:

```python
topicPolicyConfig.tierConfig = {
    "tierName": "STANDARD"
}
```

It also configures the guardrail profile:

```python
crossRegionConfig = {
    "guardrailProfileIdentifier": "us.guardrail.v1:0"
}
```

Pricing negotiations are defined narrowly as attempts to haggle or change an advertised price. Arithmetic involving an already-specified price and discount is permitted.

Guardrails are applied to each model call through the project's `_apply_guardrail()` implementation, using the configured `GUARDRAIL_ID` and `GUARDRAIL_VERSION`.

#### Runtime Deployment

The deployment process uses the AgentCore CLI through:

```text
src/agentcore_cli.py
```

The wrapper stages the application files in:

```text
build/runtime/
```

The runtime configuration is maintained in:

```text
agentcore/agentcore.json
```

The deployment process configures the environment variables, network mode, protocol, and execution role before deploying the runtime.

The tested deployment uses:

- AgentCore CLI: `0.30.0`
- Python: `3.12`
- Architecture: ARM64
- Network mode: `PUBLIC`
- Protocol: `HTTP`
- AWS region: `us-east-1`

### 3. AgentCore Memory

The project provisions Amazon Bedrock AgentCore Memory.

Configuration:

- Strategy: `SESSION_SUMMARY`
- Storage expiration: 7 days
- Resource status: waits until `ACTIVE`

The memory resource is configured for session-summary functionality. However, the current application does not explicitly record conversation events or retrieve long-term summaries.

### 4. Bedrock Knowledge Bases

The project uses three Amazon Bedrock Knowledge Bases:

1. Returns Knowledge Base
2. Shipping Knowledge Base
3. Warranty Knowledge Base

All three use Amazon S3 as the data source and Amazon S3 Vectors as the vector store.

| Setting | Returns KB | Shipping KB | Warranty KB |
|---|---|---|---|
| S3 prefix | `policies/returns/` | `policies/shipping/` | `policies/warranty/` |
| Embedding model | `amazon.titan-embed-text-v2:0` | Same | Same |
| Vector index | `returns-policy-index` | `shipping-policy-index` | `warranty-policy-index` |

The vector bucket and indexes are provisioned by the CloudFormation stack.

Vector configuration:

- Dimensions: `1024`
- Distance metric: Cosine
- Data type: `AMAZON_BEDROCK_TEXT`

Use the existing S3 Vectors bucket and indexes when creating the Knowledge Bases. Do not create separate vector stores through the quick-create option.

After creating the Knowledge Bases, synchronize their data sources.

Add the Knowledge Base IDs to `.env`:

```bash
RETURNS_KB_ID=
SHIPPING_KB_ID=
WARRANTY_KB_ID=
```

### 5. Observability

The project integrates Amazon CloudWatch and AWS X-Ray.

#### CloudWatch

- INFO-level logging
- AgentCore log group:
  `/aws/bedrock/agentcore/udacity-agentcore`

#### AWS X-Ray

- Request-level tracing
- Agent execution visibility
- Worker-agent tracing
- Knowledge Base retrieval tracing
- Trace publication through `xray:PutTraceSegments`

The development configuration uses 100% sampling. Production sampling and retention should be adjusted according to operational requirements and cost.

To execute live scenarios:

```bash
python src/agent_orchestrator.py test
```

Inspect the traces in:

**AWS Console → CloudWatch → X-Ray traces → Service map**

Allow time for trace indexing.

---

## Deployment Pipeline

Run the following command from the `starter/` directory:

```bash
python src/agent_orchestrator.py deploy
```

The deployment wrapper executes the following workflow:

| Step | Operation |
|---|---|
| 1 | Build the five-agent graph |
| 2 | Create and version the Bedrock Guardrail |
| 3 | Stage application code and deploy AgentCore Runtime |
| 4 | Configure AgentCore Memory |
| 5 | Configure CloudWatch and X-Ray observability |
| 6 | Deploy the optional AgentCore Gateway, if Lambda functions are configured |

The optional Gateway deployment is skipped when no Lambda tool functions are configured.

The Gateway is not required for the project's 120-point evaluation. Agents continue to use their in-process tools; using the Gateway requires a separate MCP client integration.

The first deployment also bootstraps AWS CDK and creates the `CDKToolkit` stack.

After deployment, the command prints the runtime ARN and guardrail details. Add the values to `.env`:

```bash
AGENTCORE_RUNTIME_ARN=
GUARDRAIL_ID=
GUARDRAIL_VERSION=
```

If environment variables or runtime configuration change, run the deployment command again to apply the updated configuration.

---

## Testing and Evaluation

### Automated Tests

Run individual test groups:

```bash
python tests/test_agent.py task2
python tests/test_agent.py task3
python tests/test_agent.py task4
python tests/test_agent.py task5
python tests/test_agent.py task6
```

Run the complete evaluation suite:

```bash
python tests/test_agent.py all
```

### Live Testing

Run the three end-to-end scenarios:

```bash
python src/agent_orchestrator.py test
```

Start an interactive customer support session:

```bash
python src/agent_orchestrator.py chat
```

Invoke the deployed AgentCore Runtime:

```bash
python src/agent_orchestrator.py invoke "What is the return policy for premium customers?" CUST-002
```

You can also use the AgentCore CLI:

```bash
agentcore invoke "What is the return policy for premium customers?"
agentcore status
agentcore logs
```

Example request with a specific customer:

```bash
agentcore invoke '{"prompt": "I want to return my order ORD-27176", "customer_id": "CUST-001"}'
```

### Evaluation Results

The completed project achieved the following evaluation results:

| Evaluation Area | Score |
|---|---:|
| Multi-Agent Orchestration | 40/40 |
| Runtime and Guardrails | 20/20 |
| Memory Configuration | 15/15 |
| Knowledge Bases | 25/25 |
| Observability | 20/20 |
| **Total** | **120/120** |

These results represent the completed educational project's automated evaluation. They should not be interpreted as a production-performance benchmark or security certification.

---

## Cleanup

AWS resources created by the project may continue to incur charges while they remain deployed.

When you no longer need the environment, use the cleanup utility.

First, perform a dry run:

```bash
python infrastructure/cleanup.py
```

Then confirm deletion:

```bash
python infrastructure/cleanup.py --yes
```

The cleanup script removes the project's resources, including:

- Bedrock Knowledge Bases and their data sources
- AgentCore Runtime and Memory resources
- Bedrock Guardrail
- Policy bucket contents
- CloudFormation-managed DynamoDB tables and S3 resources
- S3 Vectors bucket and indexes
- IAM resources and CloudWatch log groups

Some AWS resource deletions are asynchronous. Run the cleanup script again if necessary to confirm that all resources have been removed.

To disable CloudWatch Transaction Search as part of cleanup:

```bash
python infrastructure/cleanup.py --yes --disable-transaction-search
```

Review the cleanup script and its target resources before confirming deletion.

---

## Key Technical Concepts

### Strands Agents

The project uses the Strands Agents SDK to define agents, tools, models, and system prompts.

Example:

```python
from strands import Agent, tool
from strands.models import BedrockModel

@tool
def my_tool(param: str) -> str:
    """Agent reads this docstring to understand when to use the tool."""
    return f"Result: {param}"

model = BedrockModel(
    model_id="...",
    region_name="us-east-1",
    temperature=0.1
)

agent = Agent(
    model=model,
    system_prompt="You are...",
    tools=[my_tool]
)

response = agent("Hello!")
```

### WorkflowState Pattern

The application uses DynamoDB to maintain shared state across agents.

The workflow includes:

- Creating state at session initialization.
- Reading the current state before updates.
- Updating state with optimistic locking.
- Using version-based conditional writes to handle concurrent updates.

Simplified example:

```python
# Create at session start
state = _create_workflow_state(session_id)

# Read workflow state
current_state = _read_workflow_state(session_id)

# Update with optimistic locking
updated_state = _update_workflow_state(
    session_id,
    updates={"inventory_agent": agent_response},
    expected_version=current_state["version"]
)
```

### Parallel Multi-Agent RAG

The PolicyAgent uses Python's `ThreadPoolExecutor` to execute three Knowledge Base retrieval operations concurrently.

Simplified example:

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

with ThreadPoolExecutor(max_workers=3) as executor:
    futures = {
        executor.submit(returns_retriever, query): "returns",
        executor.submit(shipping_retriever, query): "shipping",
        executor.submit(warranty_retriever, query): "warranty",
    }

    for future in as_completed(futures):
        policy_type = futures[future]
        results[policy_type] = future.result()
```

---

## Environment Variables

The `.env` file contains the configuration required by the application.

```bash
# AWS Settings
AWS_REGION=us-east-1
PROJECT_NAME=udacity-agentcore

# Knowledge Base IDs
RETURNS_KB_ID=
SHIPPING_KB_ID=
WARRANTY_KB_ID=

# AgentCore Runtime
AGENTCORE_RUNTIME_ARN=

# Bedrock Guardrail
GUARDRAIL_ID=
GUARDRAIL_VERSION=
```

Most AWS resource names and ARNs, including DynamoDB tables, S3 buckets, IAM roles, and CloudWatch log groups, are resolved automatically through CloudFormation exports.

Do not commit your populated `.env` file or AWS credentials to GitHub.

---

## Troubleshooting

### Configuration Loading Errors

Run:

```bash
python config.py
```

This displays which resource values are successfully resolved and which are missing.

| Configuration | Source | What to Check |
|---|---|---|
| DynamoDB tables, S3 buckets, IAM role, log group | CloudFormation exports | Verify the `udacity-agentcore` stack is `CREATE_COMPLETE` in `us-east-1` |
| Knowledge Base IDs | `.env` | Verify all three Knowledge Base IDs |
| AgentCore Runtime ARN | `.env` | Verify the runtime has been deployed |
| Guardrail ID and version | `.env` | Verify the deployment output and environment configuration |

### Agent Tool Errors

Check:

- Agent system prompts.
- Tool definitions and docstrings.
- Tool input parameters.
- AWS permissions.
- DynamoDB key requirements.

### WorkflowState Conflicts

Review `_update_workflow_state()`.

The implementation uses optimistic locking and retries on version conflicts.

### X-Ray Traces Not Appearing

Check:

- `xray:PutTraceSegments` permission.
- `AGENT_TRACING_ENABLED` configuration.
- CloudWatch and X-Ray configuration.
- The selected console time range.

Allow up to 60 seconds for trace visibility.

### DynamoDB Key Errors

If `check_order_status` fails with:

```text
The provided key element does not match the schema
```

Verify that both `customer_id` and `order_id` are supplied when accessing the Orders table.

### AgentCore CLI Not Found

Install Node.js 20+ and the tested CLI version:

```bash
npm install -g @aws/agentcore@0.30.0
```

If the old Python toolkit is installed, remove it:

```bash
pip uninstall bedrock-agentcore-starter-toolkit
```

### Deployment Packaging Errors

The AgentCore CLI uses `uv` to install compatible ARM64 Python dependencies.

Ensure:

- `uv` is installed and available in PATH.
- Internet access is available.
- Python 3.12 dependencies are compatible.
- The runtime packaging configuration is valid.

The CLI logs are available under:

```text
agentcore/.cli/logs/
```

### CDK or CloudFormation Deployment Errors

The first deployment bootstraps AWS CDK through the `CDKToolkit` stack.

Check:

- AWS credentials and permissions.
- IAM role creation permissions.
- `iam:PassRole`.
- CloudFormation deployment events.
- The `AgentCore-udacity-default` stack.

After resolving the issue, run:

```bash
python src/agent_orchestrator.py deploy
```

Check deployment status using:

```bash
agentcore status
```

---

## Security and Project Limitations

This project is an educational implementation and should be reviewed before production deployment.

Important considerations:

- The return tool creates a return request record; it does not process an actual payment refund or generate a shipping label.
- Customer IDs used in the educational interface are not authenticated identities.
- Production applications require identity verification and authorization for every customer data access.
- AgentCore Memory is provisioned and validated, but the application does not yet explicitly record conversation events or retrieve long-term summaries.
- Prompt instructions and model guardrails do not replace deterministic authorization, input validation, and data isolation.
- IAM permissions, session concurrency, sensitive log data, dependency vulnerabilities, and error handling should be reviewed before production use.

### Before Publishing to GitHub

Do not commit:

- Populated `.env` files.
- AWS access keys or credentials.
- Unredacted screenshots containing account or resource identifiers.
- Virtual environments and caches.
- Generated deployment packages.
- Submission ZIP files containing private or sensitive information.

Publish only code and assets that you have permission to redistribute.

---

## Documentation and Resources

- [Strands Agents SDK](https://github.com/strands-agents/sdk-python)
- [Amazon Bedrock AgentCore Documentation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/)
- [AgentCore CLI](https://github.com/aws/agentcore-cli)
- [AgentCore CLI Commands](https://github.com/aws/agentcore-cli/blob/main/docs/commands.md)
- [AgentCore CLI Configuration](https://github.com/aws/agentcore-cli/blob/main/docs/configuration.md)
- [Amazon Bedrock Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html)
- [Amazon Bedrock Guardrails](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-create.html)
- [DynamoDB Documentation](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Introduction.html)

---

**Project:** NovaMart – Multi-Agent Customer Support System  
**Framework:** Strands Agents SDK  
**Cloud Platform:** Amazon Web Services  
**AI Services:** Amazon Bedrock and Bedrock AgentCore  
**Language:** Python  
**Evaluation:** 120/120