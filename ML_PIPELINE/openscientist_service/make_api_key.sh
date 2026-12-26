#!/usr/bin/env bash
# Create an OpenScientist API key without a browser.
#
#   ./make_api_key.sh            # key named "colab"
#   ./make_api_key.sh mykey      # another name (making the same name again replaces that key)
#
# Prints the full name:secret key once. Put it in the Colab secret OPENSCIENTIST_LOCAL_API_KEY.
# Needs dev_mode = true (the setup answer), which allows the mock admin login on loopback.
set -euo pipefail

KEY_NAME="${1:-colab}"
WEB_URL="${OPENSCIENTIST_WEB_URL:-http://127.0.0.1:8080}"
# The web container, whether it runs in the pipeline's compose project or OpenScientist's own
CONTAINER="${OPENSCIENTIST_CONTAINER:-$(docker ps --filter label=com.docker.compose.service=openscientist --format '{{.Names}}' | head -1)}"

if [ -z "$CONTAINER" ]; then
  echo "OpenScientist web container is not running (start it with ./build_openscientist.sh)." >&2
  exit 1
fi

# 1. Make sure the admin user exists (dev-mode mock login creates and approves admin@mock.local).
code=$(curl -s -o /dev/null -w '%{http_code}' "$WEB_URL/auth/mock/admin-login")
if [ "$code" != "303" ] && [ "$code" != "302" ] && [ "$code" != "307" ]; then
  echo "Mock admin login returned HTTP $code (expected 303). Is dev_mode on and the web up at $WEB_URL?" >&2
  exit 1
fi

# 2. Create the key with OpenScientist's own code, inside its web container.
docker exec -i -e KEY_NAME="$KEY_NAME" "$CONTAINER" python - <<'PY'
import asyncio, os
from sqlalchemy import select
from openscientist.database.session import get_admin_session
from openscientist.database.models import APIKey, User
from openscientist.api.auth import generate_api_key_secret, hash_secret

NAME = os.environ["KEY_NAME"]

async def main():
    async with get_admin_session() as s:
        user = (await s.execute(select(User).where(User.email == "admin@mock.local"))).scalar_one()
        old = (await s.execute(select(APIKey).where(APIKey.user_id == user.id,
                                                    APIKey.name == NAME))).scalar_one_or_none()
        if old is not None:
            await s.delete(old)
            await s.flush()
        secret = generate_api_key_secret()
        s.add(APIKey(user_id=user.id, name=NAME, key_hash=hash_secret(secret), is_active=True))
        await s.commit()
        print(f"{NAME}:{secret}")

asyncio.run(main())
PY
