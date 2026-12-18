# Fleet Intelligence V49 â€” AWS deployment engineering

Place this folder at `D:\Fleet\CLOUD_ENGINEERING_TERRAFORM`. The Windows application, supplied
models and original launchers remain unchanged. The cloud build uses the actual
V49 project source and its 22 existing supplied model artifacts.

## Architecture

```mermaid
flowchart TD
    U[Authorised operator] --> ALB[ALB: HTTPS or health-only HTTP]
    U --> API[EKS API: operator IPv4 /32]
    subgraph V[Amazon VPC - Mumbai - two Availability Zones]
        subgraph A[Availability Zone 1]
            N1[NAT Gateway 1]
            E1[Private EKS EC2 worker 1]
            E1 --> N1
        end
        subgraph B[Availability Zone 2]
            N2[NAT Gateway 2]
            E2[Private EKS EC2 worker 2]
            E2 --> N2
        end
        ALB --> E1
        ALB --> E2
        E1 --> DB[(Private Multi-AZ RDS PostgreSQL)]
        E2 --> DB
        E1 --> RED[(Private Redis primary and replica)]
        E2 --> RED
    end
    N1 --> IGW[Internet Gateway]
    N2 --> IGW
    E1 --> SM[SageMaker ML01 and ML04]
    E2 --> SM
    ECR[ECR immutable images] --> E1
    ECR --> E2
    S3[S3 model artifacts] --> SM
    ECR --> SM
```

| Service | Configured default |
|---|---|
| Region | ap-south-1, Mumbai |
| VPC | 10.73.0.0/16; two public, two private app and two isolated data subnets |
| NAT | Two NAT Gateways, one per AZ; two Elastic IPs |
| EKS | Kubernetes 1.35; two managed node groups; AL2023 x86-64 standard |
| EC2 | t3.large, 2 vCPU / 8 GiB per node, 60 GiB disk; one node per group, maximum two |
| ALB | Public ALB, ingress from operator /32, NodePort 30080 |
| RDS | PostgreSQL 18, orderable minor selected from AWS, db.t4g.small, 30 GiB gp3, encrypted, Multi-AZ, seven-day backup retention |
| Redis | ElastiCache Redis OSS 7.1, cache.t4g.small, primary + replica, Multi-AZ and failover, TLS and AUTH |
| SageMaker | Two real-time CPU endpoints, ML01 travel time and ML04 fuel consumption; ml.m5.large, one instance each |
| ECR | Immutable image tags, scan-on-push, digest-based deployment |
| S3 | Private, versioned and encrypted; selected model bundles, held-out synthetic datasets, engineering reports |
| IAM | Cluster/node roles, SSM, scoped SageMaker execution role, EKS Pod Identity for endpoint invocation |
| Secrets | RDS managed master password; generated runtime, Redis and browser credentials |
| Monitoring | EKS API/audit/authenticator logs, ALB/RDS and SageMaker alarms, SageMaker log groups |

The two NAT Gateways provide same-AZ outbound Internet access for the private
nodes; database subnets have no default Internet route. S3 gateway endpoint
routes are included to avoid unnecessary NAT processing for S3.

Two application replicas are scheduled on distinct nodes. RDS is shared
transactional persistence, Redis is a shared inference cache, and the SageMaker
endpoints are called from the ML workbench and hybrid algorithms that use the ML
adapter. Each inference endpoint has a single instance; data and application
tiers have HA configuration, but individual endpoints do not have independent
multi-instance redundancy. The node maxima are configured for future resizing;
no autoscaler is installed. SSM avoids SSH ingress and keys.

The cloud-only PostgreSQL adapter retains existing lifecycle checks and
serialises writes with a transaction-level advisory lock. The local SQLite
database stays on the PC, and cloud bootstrap creates a fresh database. It does
not upload existing operational records. The RDS runtime role has table
read/write and sequence privileges but no schema DDL. Redis caches selected
model results for 60 seconds. The SageMaker containers verify the original
model hashes and use the actual trained pipelines. Other inference remains in
the application container. No GPU is required.

## Run on Windows

Prerequisites: Python 3.12, Docker Desktop Linux engine, Terraform >=1.8, AWS
CLI v2, kubectl, a configured AWS CLI profile with permissions for the listed
services, appropriate quotas and a billing account/budget. Use a sandbox AWS
account. The profile uses AWS CLI SSO or the existing profile credential
provider; no access keys are embedded. The account ID is confirmed against STS
and locked in provider configuration. Enter your actual public IPv4 when
prompted; never enter a private or invented address.

1. Start Docker Desktop and open CMD in `D:\Fleet\CLOUD_ENGINEERING_TERRAFORM`.
2. Run `Deploy_AWS.cmd plan`. It checks the account and available regional
   offerings, initializes and validates Terraform and shows a saved plan.
   No cloud resources are created. This foundation plan initially excludes
   the inference endpoints because their real image digest and S3 object keys
   do not yet exist.
3. Review configuration, service quotas, cost estimates and AWS Billing.
   `Deploy_AWS.cmd deploy` builds both Linux images and checks all 22 supplied
   model hashes. It requests `APPLY` before creating the foundation, then
   pushes immutable images and uploads verified model archives. It requests
   `ENDPOINTS` before creating the two SageMaker endpoints, initializes RDS,
   applies Kubernetes workload manifests and runs cloud smoke checks.
4. `Deploy_AWS.cmd credentials` displays the generated demo password in the
   private console (username `fleet`). `Deploy_AWS.cmd tunnel` opens
   localhost:18000 via the encrypted Kubernetes API; open the URL shown in
   Chrome. Keep CMD open while using the tunnel. Alternatively configure an
   issued ACM certificate and matching DNS name in tfvars and point that
   DNS name to ALB before HTTPS use. The HTTP ALB only returns health responses;
   it does not accept passwords. The cloud demonstration uses HTTP Basic
   authentication inside the encrypted tunnel or over TLS, separate from
   local single-user access.
5. `Deploy_AWS.cmd verify` checks live resources and runs targeted cloud tests.
6. `Deploy_AWS.cmd destroy` requires two explicit confirmations, reviews a
   saved destruction plan, and removes Terraform-managed resources. This
   destroys the demo data, versioned model bucket and ECR images; no final RDS
   snapshot is created. Preserve anything you need first. Review AWS billing
   and console afterwards for service-managed residuals or delayed charges.

Do not treat any approvals as standing permission to spend. Two NAT Gateways,
EKS, EC2, RDS Multi-AZ, Redis replication and two real-time SageMaker endpoints
are chargeable resources, even while idle. AWS Free Tier and credits may not
cover these services. No deployment takes place here.

## Configuration and file organization

The eight .tf root files and terraform.tfvars are the infrastructure contract.
Provider version is AWS 6.x; account-specific values, orderable minor version,
operator IP, image digest and S3 model object keys are discovered or supplied
during execution. No account ID, AMI ID or endpoint URL is fabricated.

`modules/` contains VPC, IAM, EKS, EC2 attachment, ALB, RDS, Redis, S3, ECR,
Secrets Manager, monitoring and SageMaker. Each module has inputs, outputs,
resource configuration and provider declaration. `fleet_cloud/` is the
cloud-only runtime, migration and smoke checks; the local project is untouched.
The runner constructs Kubernetes manifests after discovering actual resource
identifiers. The separate Dockerfile context excludes the local venv, database,
logs and credentials.

Keep Credential_file.json, runtime.auto.tfvars.json, Terraform state and plans,
kubeconfig, build files and evidence private. Terraform state and Kubernetes
secrets may contain credentials. If deployment stops part-way, retain state;
do not restart blindly or delete state. Use destroy to clean up or have a
qualified operator inspect the failed stage. To change IP for an existing
deployment, update the generated operator CIDR and review a new plan before
applying changes manually; do not widen to all addresses. Check configured
service versions and availability if AWS rejects a plan.

## Verification

Cloud smoke tests inspect two NAT Gateway states, two private EC2 nodes in
distinct AZs, RDS/Redis encryption and HA, both SageMaker endpoint states,
the supplied artifact hashes, actual RDS rollback-only writes and DDL denial,
Redis TLS read/write, hosted-vs-local prediction parity, authenticated HTTP
routes, ALB health and Systems Manager registration.

Local Windows/target AWS execution is necessary before reporting a successful
deployment. See VALIDATION_REPORT.md for package-level checks.

Official implementation references:
- https://docs.aws.amazon.com/eks/latest/userguide/creating-a-vpc.html
- https://docs.aws.amazon.com/eks/latest/userguide/config-cluster-endpoint.html
- https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html
- https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ContainerDefinition.html
- https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/sagemaker_endpoint_configuration
- https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/eks_pod_identity_association

