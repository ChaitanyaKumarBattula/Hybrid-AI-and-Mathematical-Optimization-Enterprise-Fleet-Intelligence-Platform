"""Fleet V49 deployment controller. All chargeable actions need explicit consent.
Uses the installed AWS CLI, Docker, Terraform and kubectl; no embedded credentials.
"""
import argparse, base64, hashlib, ipaddress, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request, urllib.error
from datetime import datetime
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUNTIME=HERE/"runtime.auto.tfvars.json"
KUBECONFIG=HERE/"kubeconfig"
EVIDENCE=HERE/"evidence"/datetime.now().strftime("%Y%m%d-%H%M%S")
EVIDENCE.mkdir(parents=True,exist_ok=True)
ENV=os.environ.copy()
SUMMARY=EVIDENCE/"summary.txt"
CFG={}
ACCOUNT=""
REGION=""
SECRET_VALUES=[]

def say(message):
    print(message,flush=True)
    with SUMMARY.open("a",encoding="utf-8") as f: f.write(message+"\n")
def redact(s):
    for v in SECRET_VALUES:
        if v:s=s.replace(v,"[REDACTED]")
    return s
def run(*args, input=None, sensitive=False, allow_fail=False, echo=False):
    # Sensitive values go via stdin/environment, never as command-line options.
    p=subprocess.run([str(x) for x in args],cwd=HERE,env=ENV,input=input,
                     text=True,encoding="utf-8",errors="replace",stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if echo and not sensitive: print(redact(p.stdout),end="",flush=True)
    if p.returncode and not allow_fail:
        if not sensitive:say(redact(p.stderr[-4000:]))
        raise RuntimeError(f"{Path(str(args[0])).name} failed (exit {p.returncode})")
    return p
def aws(*args,sensitive=False):
    return run("aws",*args,"--region",REGION,"--no-cli-pager",sensitive=sensitive).stdout
def aj(*args,sensitive=False):
    return json.loads(aws(*args,"--output","json",sensitive=sensitive))
def tf(*args,**kw):return run("terraform",*args,**kw)
def kube(*args,**kw):return run("kubectl","--kubeconfig",KUBECONFIG,*args,**kw)
def kj(*args):return json.loads(kube(*args,"-o","json").stdout)
def consent(word,description):
    say(description)
    if input(f"Type {word} to continue: ").strip()!=word:raise RuntimeError("Approval declined; stopped without this action")
def read_tfvars():
    values={}
    for line in (HERE/"terraform.tfvars").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):continue
        k,sep,v=line.partition("=")
        if not sep:raise ValueError("Expected literal tfvars assignment")
        values[k.strip()]=json.loads(v.strip())
    return values
def configure():
    global CFG,REGION,ACCOUNT
    CFG=read_tfvars();REGION=CFG["aws_region"]
    if bool(CFG["certificate_arn"])!=bool(CFG["application_domain"]):raise ValueError("Set both ACM certificate ARN and matching domain, or leave both blank")
    for exe in ("aws","terraform","kubectl","docker"):
        if not shutil.which(exe):raise RuntimeError(f"{exe} is not installed or not on PATH")
    cred=json.loads((HERE/"Credential_file.json").read_text())
    profile=cred.get("aws_profile","").strip()
    if not profile:
        profile=input("Existing AWS CLI profile name: ").strip()
        if not profile:raise ValueError("A configured AWS CLI profile is required")
        cred["aws_profile"]=profile
        (HERE/"Credential_file.json").write_text(json.dumps(cred,indent=2))
    for key in ("AWS_ACCESS_KEY_ID","AWS_SECRET_ACCESS_KEY","AWS_SESSION_TOKEN","AWS_SECURITY_TOKEN","AWS_DEFAULT_PROFILE"):
        ENV.pop(key,None)
    ENV["AWS_PROFILE"]=profile
    ENV["AWS_DEFAULT_REGION"]=REGION
    ENV["AWS_REGION"]=REGION
    ENV["AWS_PAGER"]=""
    try: identity=aj("sts","get-caller-identity")
    except RuntimeError:
        if cred.get("authentication_method")!="sso":raise
        subprocess.run(["aws","sso","login","--profile",profile],env=ENV,check=True)
        identity=aj("sts","get-caller-identity")
    ACCOUNT=identity["Account"]
    expected=cred.get("aws_account_id")
    if expected and expected!=ACCOUNT:raise ValueError("AWS account differs from credential configuration")
    if not expected:
        consent("ACCOUNT",f"Authenticated account {ACCOUNT} in {REGION}. Confirm this is the intended AWS account.")
        cred["aws_account_id"]=ACCOUNT
        (HERE/"Credential_file.json").write_text(json.dumps(cred,indent=2))
    say(f"Authenticated AWS account {ACCOUNT}, region {REGION}")
def preflight():
    # Select a genuinely orderable PostgreSQL 18 minor for the requested class.
    order=aj("rds","describe-orderable-db-instance-options","--engine","postgres","--db-instance-class",CFG["db_instance_class"])
    versions={o["EngineVersion"] for o in order["OrderableDBInstanceOptions"] if o.get("MultiAZCapable") and o["EngineVersion"].split(".")[0]==CFG["postgres_version"].split(".")[0]}
    if not versions:raise RuntimeError("Requested PostgreSQL version/class cannot be ordered Multi-AZ in this region")
    version=max(versions,key=lambda v:tuple(int(x) for x in v.split(".") if x.isdigit()))
    azs=sorted(x["ZoneName"] for x in aj("ec2","describe-availability-zones","--filters","Name=state,Values=available","Name=zone-type,Values=availability-zone")["AvailabilityZones"])[:2]
    if len(azs)!=2:raise RuntimeError("Two available standard AZs required")
    offer=aj("ec2","describe-instance-type-offerings","--location-type","availability-zone","--filters",f"Name=instance-type,Values={CFG['instance_type']}")
    if not set(azs)<= {o["Location"] for o in offer["InstanceTypeOfferings"]}:raise RuntimeError("Requested EC2 type unavailable in both selected AZs")
    if CFG["db_multi_az"] is not True or CFG["redis_replicas"]<1:raise RuntimeError("This approved baseline requires Multi-AZ database and Redis replica")
    existing=json.loads(RUNTIME.read_text()) if RUNTIME.exists() else {}
    if existing and existing["aws_account_id"]!=ACCOUNT:raise RuntimeError("State configuration belongs to another account")
    ip=ipaddress.ip_address(input("Your current public IPv4 (for EKS API and ALB /32): ").strip()) if not existing else ipaddress.ip_address(existing["operator_cidr"].split("/")[0])
    if ip.version!=4 or not ip.is_global:raise ValueError("A globally routable IPv4 is required")
    if not existing:
        existing={"aws_account_id":ACCOUNT,"operator_cidr":str(ip)+"/32","postgres_version":version,"deploy_endpoints":False}
        RUNTIME.write_text(json.dumps(existing,indent=2))
    say(f"Preflight: {azs}; RDS PostgreSQL {existing['postgres_version']}; restricted operator CIDR {existing['operator_cidr']}")
    eks=aj("eks","describe-cluster-versions","--cluster-versions",CFG["kubernetes_version"])
    if not any(v.get("clusterVersion")==CFG["kubernetes_version"] for v in eks.get("clusterVersions",[])):
        raise RuntimeError("Configured EKS version is not available")
    redis_versions=aj("elasticache","describe-cache-engine-versions","--engine","redis","--engine-version",CFG["redis_version"])
    if not redis_versions.get("CacheEngineVersions"):raise RuntimeError("Configured Redis version is unavailable")
    say("EC2/RDS offerings and EKS/Redis versions verified. SageMaker capacity, quotas and billing eligibility are not guaranteed.")
def init():
    tf("init","-input=false",echo=True)
    tf("validate",echo=True)
def planned(name, destroy=False):
    plan=HERE/name
    tf("plan","-input=false",*(["-destroy"] if destroy else []),f"-out={plan}",echo=True)
    return plan
def apply(plan,word):
    consent(word,"Review the plan, AWS Billing and charges. NAT, EKS, EC2, RDS Multi-AZ, Redis and SageMaker may incur substantial continuing cost.")
    tf("apply","-input=false",plan,echo=True)
def outputs():
    return {k:v["value"] for k,v in json.loads(tf("output","-json",sensitive=True).stdout).items()}
def connect_cluster(o):
    aws("eks","update-kubeconfig","--name",o["cluster_name"],"--kubeconfig",str(KUBECONFIG))
    kube("get","nodes",echo=True)
def docker_build():
    # Build and check real app images before authorising chargeable infrastructure.
    for target in ("application","inference"):
        run("docker","build","--platform","linux/amd64","--target",target,
            "-f",HERE/"Dockerfile.cloud","-t",f"fleet-{target}:v49",ROOT,echo=True)
    run("docker","run","--rm","--entrypoint","python","fleet-application:v49","-c",
        "from WEB_APP import models; [models.verify_artifact(n) for n in range(1,23)]; import WEB_APP.main; print('22 artifact checks and import PASS')",echo=True)
    say("Docker build, application import, and 22 supplied artifact checksum checks PASS")
def push(o):
    repo=o["ecr_url"]; registry=repo.split("/")[0]
    token=aws("ecr","get-login-password",sensitive=True)
    SECRET_VALUES.append(token.strip())
    run("docker","login","--username","AWS","--password-stdin",registry,input=token,sensitive=True)
    digests={}
    for target in ("application","inference"):
        tag=target+"-"+datetime.now().strftime("%Y%m%d%H%M%S")
        full=repo+":"+tag
        run("docker","tag",f"fleet-{target}:v49",full)
        run("docker","push",full,echo=True)
        d=aj("ecr","describe-images","--repository-name",o["ecr_name"],"--image-ids","imageTag="+tag)["imageDetails"][0]["imageDigest"]
        if not re.fullmatch("sha256:[a-f0-9]{64}",d):raise ValueError("Unexpected digest")
        digests[target]=repo+"@"+d
    return digests
def model_upload(o):
    build=HERE/"build";build.mkdir(exist_ok=True)
    keys={}
    for mid in ("ML01","ML04"):
        d=ROOT/"SAVED_MODELS"/mid/"supplied";p=d/"pipeline.joblib"
        meta=json.loads((d/"metadata.json").read_text())
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        if sha!=meta["artifact_sha256"]:raise RuntimeError(mid+" checksum mismatch")
        archive=build/f"{mid}-{sha[:16]}.tar.gz"
        with tarfile.open(archive,"w:gz") as t:
            for file in (p,d/"metadata.json"):t.add(file,arcname=file.name)
        key=f"models/{mid}/{sha}/model.tar.gz"
        aws("s3","cp",str(archive),f"s3://{o['bucket']}/{key}","--only-show-errors")
        aj("s3api","head-object","--bucket",o["bucket"],"--key",key)
        keys[mid]=key
    # Upload synthetic held-out data and project engineering reports for the two hosted models.
    for mid in ("ML01","ML04"):
        src=next((ROOT/"MODELS").glob(mid+"_*"))
        aws("s3","cp",str(src/"DATASETS"/"test.csv"),f"s3://{o['bucket']}/datasets/{mid}/test.csv","--only-show-errors")
        aws("s3","cp",str(ROOT/"WEB_APP"/"reports"/f"{mid}_Engineering_Report.docx"),f"s3://{o['bucket']}/reports/{mid}.docx","--only-show-errors")
    return keys
def secret(arn):
    value=json.loads(aj("secretsmanager","get-secret-value","--secret-id",arn,sensitive=True)["SecretString"])
    SECRET_VALUES.extend(str(v) for v in value.values())
    return value
def apply_json(obj,sensitive=False):
    kube("apply","-f","-",input=json.dumps(obj),sensitive=sensitive)
def meta(name):return {"name":name,"namespace":"fleet"}
def secret_obj(name,values):
    return {"apiVersion":"v1","kind":"Secret","metadata":meta(name),"type":"Opaque","stringData":values}
def env_from(name):return [{"secretRef":{"name":name}}]
def deploy_app(o,image):
    connect_cluster(o)
    apply_json({"apiVersion":"v1","kind":"Namespace","metadata":{"name":"fleet"}})
    apply_json({"apiVersion":"v1","kind":"ServiceAccount","metadata":meta("fleet-app")})
    sec=secret(o["app_secret_arn"]);master=secret(o["db_master_secret_arn"])
    runtime={"DB_HOST":o["db_host"],"DB_PASSWORD":sec["db_runtime"],"REDIS_HOST":o["redis_host"],"REDIS_PASSWORD":sec["redis_password"],
             "DEMO_PASSWORD":sec["demo_password"],"AWS_REGION":REGION,"ML01_ENDPOINT":o["sage_endpoints"]["ML01"],"ML04_ENDPOINT":o["sage_endpoints"]["ML04"]}
    apply_json(secret_obj("fleet-runtime",runtime),True)
    apply_json(secret_obj("fleet-bootstrap",{"DB_HOST":o["db_host"],"DB_PASSWORD":sec["db_runtime"],"MASTER_USER":master["username"],"MASTER_PASSWORD":master["password"]}),True)
    try:
        job={"apiVersion":"batch/v1","kind":"Job","metadata":meta("fleet-bootstrap"),
             "spec":{"backoffLimit":0,"ttlSecondsAfterFinished":120,"template":{"spec":{"restartPolicy":"Never","containers":[{"name":"bootstrap","image":image,"command":["python","-m","fleet_cloud.bootstrap"],"envFrom":env_from("fleet-bootstrap")} ]}}}}
        apply_json(job)
        kube("-n","fleet","wait","--for=condition=complete","job/fleet-bootstrap","--timeout=300s")
        say("RDS PostgreSQL bootstrap job completed")
    finally:
        kube("-n","fleet","delete","job","fleet-bootstrap","--ignore-not-found",allow_fail=True)
        kube("-n","fleet","delete","secret","fleet-bootstrap","--ignore-not-found",allow_fail=True)
    labels={"app":"fleet"}
    container={"name":"web","image":image,"ports":[{"containerPort":8000}],"envFrom":env_from("fleet-runtime"),
               "resources":{"requests":{"cpu":"500m","memory":"1536Mi"},"limits":{"cpu":"2","memory":"5Gi"}},
               "securityContext":{"allowPrivilegeEscalation":False,"capabilities":{"drop":["ALL"]},"runAsNonRoot":True,"runAsUser":10001},
               "readinessProbe":{"httpGet":{"path":"/health/","port":8000},"periodSeconds":10,"timeoutSeconds":8},
               "startupProbe":{"httpGet":{"path":"/health/","port":8000},"periodSeconds":10,"failureThreshold":60,"timeoutSeconds":8}}
    deploy={"apiVersion":"apps/v1","kind":"Deployment","metadata":meta("fleet"),
            "spec":{"replicas":2,"selector":{"matchLabels":labels},"template":{"metadata":{"labels":labels},
            "spec":{"serviceAccountName":"fleet-app","containers":[container],
                    "affinity":{"podAntiAffinity":{"requiredDuringSchedulingIgnoredDuringExecution":[{"labelSelector":{"matchLabels":labels},"topologyKey":"kubernetes.io/hostname"}]}}}}}}
    apply_json(deploy)
    apply_json({"apiVersion":"v1","kind":"Service","metadata":meta("fleet"),"spec":{"type":"NodePort","externalTrafficPolicy":"Local","selector":labels,"ports":[{"port":8000,"targetPort":8000,"nodePort":30080}]}})
    apply_json({"apiVersion":"policy/v1","kind":"PodDisruptionBudget","metadata":meta("fleet"),"spec":{"minAvailable":1,"selector":{"matchLabels":labels}}})
    kube("-n","fleet","rollout","status","deployment/fleet","--timeout=900s",echo=True)
    say("Two anti-affined Fleet replicas deployed")
def http_smoke(o):
    sec=secret(o["app_secret_arn"])
    port="18001"
    token=base64.b64encode(("fleet:"+sec["demo_password"]).encode()).decode()
    cmd=["kubectl","--kubeconfig",str(KUBECONFIG),"-n","fleet","port-forward","service/fleet",port+":8000","--address","127.0.0.1"]
    p=subprocess.Popen(cmd,env=ENV,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        base="http://127.0.0.1:"+port
        for _ in range(40):
            if p.poll() is not None:raise RuntimeError("Port-forward exited")
            try:
                with urllib.request.urlopen(base+"/health/",timeout=2) as r:
                    if r.status==200:break
            except OSError:time.sleep(1)
        else:raise RuntimeError("Port-forward health timeout")
        try:urllib.request.urlopen(base+"/",timeout=10)
        except urllib.error.HTTPError as exc:
            if exc.code!=401:raise
        else:raise RuntimeError("Unauthenticated browser access unexpectedly permitted")
        for path in ("/","/master-data","/shipment-management","/fleet-management","/ml","/ai","/optimisation","/command-centre","/analytics-centre","/engineering"):
            with urllib.request.urlopen(urllib.request.Request(base+path,headers={"Authorization":"Basic "+token}),timeout=20) as r:
                assert r.status==200
        say("Authenticated browser routes and anonymous access denial PASS")
    finally:
        p.terminate()
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:p.kill()

def verify(o):
    connect_cluster(o)
    nat=aj("ec2","describe-nat-gateways","--nat-gateway-ids",*o["nat_gateway_ids"])["NatGateways"]
    assert len(nat)==2 and all(n["State"]=="available" for n in nat)
    n=aj("ec2","describe-instances","--filters",f"Name=vpc-id,Values={o['vpc_id']}","Name=instance-state-name,Values=running")
    nodes=[i for r in n["Reservations"] for i in r["Instances"]]
    assert len(nodes)>=2 and len({i["Placement"]["AvailabilityZone"] for i in nodes})>=2 and all(not i.get("PublicIpAddress") for i in nodes)
    r=aj("rds","describe-db-instances","--db-instance-identifier",o["db_id"])["DBInstances"][0]
    assert r["MultiAZ"] and r["StorageEncrypted"] and not r["PubliclyAccessible"] and r["DBInstanceStatus"]=="available"
    r=aj("elasticache","describe-replication-groups","--replication-group-id",o["redis_id"])["ReplicationGroups"][0]
    assert r["MultiAZ"]=="enabled" and r["AutomaticFailover"]=="enabled" and r["TransitEncryptionEnabled"] and r["AtRestEncryptionEnabled"]
    for name in o["sage_endpoints"].values():
        assert aj("sagemaker","describe-endpoint","--endpoint-name",name)["EndpointStatus"]=="InService"
    say("AWS resources verified: two NAT gateways, private EC2 nodes in two AZs, encrypted Multi-AZ RDS/Redis, two SageMaker endpoints")
    kube("-n","fleet","exec","deployment/fleet","--","python","-m","fleet_cloud.probe",echo=True)
    deadline=time.monotonic()+300
    while time.monotonic()<deadline:
        targets=aj("elbv2","describe-target-health","--target-group-arn",o["target_group"])["TargetHealthDescriptions"]
        if len([t for t in targets if t["TargetHealth"]["State"]=="healthy"])>=2:break
        time.sleep(10)
    else:raise RuntimeError("Two healthy ALB targets not verified")
    with urllib.request.urlopen("http://"+o["alb_dns"]+"/health/",timeout=15) as r:
        assert json.load(r)["status"]=="ready"
    say("ALB health and two healthy backends PASS")
    # SSM registration is independently checked for each discovered private node.
    ids={i["InstanceId"] for i in nodes}
    managed=aj("ssm","describe-instance-information")["InstanceInformationList"]
    assert ids <= {i["InstanceId"] for i in managed if i["PingStatus"]=="Online"}
    say("Systems Manager online status PASS")
    http_smoke(o)
    access={"region":REGION,"cluster":o["cluster_name"],"alb_hostname":o["alb_dns"],
            "nat_gateway_ids":o["nat_gateway_ids"],"private_nodes":[{"id":i["InstanceId"],"az":i["Placement"]["AvailabilityZone"],"private_ip":i["PrivateIpAddress"]} for i in nodes],
            "sagemaker_endpoints":o["sage_endpoints"],"browser":"http://127.0.0.1:18000/ via authenticated tunnel"}
    (HERE/"AWS_Access_Details.txt").write_text(json.dumps(access,indent=2))
def tunnel(o):
    connect_cluster(o)
    say("Browser tunnel: http://127.0.0.1:18000/ (user fleet; get password via credentials command). Keep CMD open, Ctrl+C to stop.")
    subprocess.run(["kubectl","--kubeconfig",str(KUBECONFIG),"-n","fleet","port-forward","service/fleet","18000:8000","--address","127.0.0.1"],env=ENV,check=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",nargs="?",default="plan",choices=["plan","deploy","verify","tunnel","credentials","destroy"])
    a=ap.parse_args();configure()
    if a.mode in ("plan","deploy"):
        preflight();init()
        if a.mode=="plan":
            planned("fleet-foundation.tfplan");say("Plan only; no chargeable resources were created. First-stage plan excludes the two endpoints until real image and artifact identifiers exist.");return
        if tf("state","list",allow_fail=True).stdout.strip() or json.loads(RUNTIME.read_text()).get("deploy_endpoints"):raise RuntimeError("Existing or partial deployment detected. Use verify, tunnel or destroy rather than overwrite.")
        docker_build();apply(planned("fleet-foundation.tfplan"),"APPLY")
        o=outputs();images=push(o);keys=model_upload(o)
        r=json.loads(RUNTIME.read_text());r.update(deploy_endpoints=True,inference_image=images["inference"],model_keys=keys)
        RUNTIME.write_text(json.dumps(r,indent=2))
        apply(planned("fleet-sagemaker.tfplan"),"ENDPOINTS")
        o=outputs();deploy_app(o,images["application"]);verify(o)
        say("Cloud deployment and sampled verification completed. Use Deploy_AWS.cmd tunnel to open access or destroy for cleanup.")
        return
    if not RUNTIME.exists():raise RuntimeError("No deployment runtime configuration found")
    if json.loads(RUNTIME.read_text())["aws_account_id"]!=ACCOUNT:raise RuntimeError("Runtime configuration belongs to another AWS account")
    if a.mode=="destroy":
        init()
        consent("DESTROY","Destruction deletes the disposable Fleet infrastructure, RDS data, S3 object versions and ECR images. Back up anything needed; retain state.")
        plan=planned("fleet-destroy.tfplan",True)
        consent("DELETE","Review the destruction plan before final approval.")
        tf("apply","-input=false",plan,echo=True)
        if tf("state","list").stdout.strip():raise RuntimeError("Terraform state still contains resources")
        RUNTIME.unlink()
        say("Terraform-managed resources destroyed; review AWS console for residual service-managed resources and billing.")
        return
    o=outputs()
    if a.mode=="verify":verify(o)
    elif a.mode=="tunnel":tunnel(o)
    elif a.mode=="credentials":
        v=secret(o["app_secret_arn"]);print("Private console only: username fleet\nPassword:",v["demo_password"])
if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:say("Stopped by operator");sys.exit(1)
    except Exception as exc:say("STOP: "+redact(str(exc)));sys.exit(1)
