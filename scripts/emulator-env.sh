# Source this file (". scripts/emulator-env.sh") to point the AWS CLI and Spark S3A at a
# local AWS Emulator on port 9297 instead of real AWS. Testing only; never for the assessed run.
# Start the emulator first (see README "Test S3 locally with AWS Emulator").
E="$HOME/.aws/emulator/9297"
export AWS_ENDPOINT_URL=https://127.0.0.1:9297
export AWS_SHARED_CREDENTIALS_FILE="$E/emulator_credentials"   # per-run keys written by the emulator (CLI, SDK v2)
export AWS_CREDENTIAL_PROFILES_FILE="$AWS_SHARED_CREDENTIALS_FILE"  # same file for the v1 SDK used by Hadoop S3A
export AWS_CONFIG_FILE="$E/config"
export AWS_CA_BUNDLE="$E/ca.pem"
export AWS_EC2_METADATA_DISABLED=true
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
# Java (Spark S3A) must trust the emulator's self-signed certificate.
export JAVA_TOOL_OPTIONS="-Djavax.net.ssl.trustStore=$E/truststore.p12 -Djavax.net.ssl.trustStoreType=PKCS12 -Djavax.net.ssl.trustStorePassword="
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE
