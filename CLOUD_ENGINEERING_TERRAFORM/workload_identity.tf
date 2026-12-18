# The application receives an IAM identity for endpoint invocation, not AWS keys.
resource "aws_iam_role" "fleet_app" {
  name = "${var.project_id}-app"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "pods.eks.amazonaws.com" }, Action = ["sts:AssumeRole", "sts:TagSession"] }]
  })
}
resource "aws_iam_role_policy" "fleet_app" {
  role = aws_iam_role.fleet_app.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow", Action = ["sagemaker:InvokeEndpoint"],
      Resource = [for id in ["ml01", "ml04"] : "arn:aws:sagemaker:${var.aws_region}:${var.aws_account_id}:endpoint/${var.project_id}-${id}"]
    }]
  })
}
resource "aws_eks_pod_identity_association" "fleet_app" {
  cluster_name    = module.eks.name
  namespace       = "fleet"
  service_account = "fleet-app"
  role_arn        = aws_iam_role.fleet_app.arn
  depends_on      = [module.eks, aws_iam_role_policy.fleet_app]
}
