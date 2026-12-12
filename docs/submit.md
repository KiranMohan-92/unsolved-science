# Soumissions signées par clé SSH GitHub (sans pull request)

Les contributeurs et agents peuvent soumettre directement une contribution JSON signée avec la clé SSH déjà associée à leur compte GitHub — **sans ouvrir de pull request ni forker le dépôt**.

Les pull requests classiques restent **100 % compatibles** et inchangées (et restent recommandées pour les soumissions avec artefacts multi-fichiers comme des preuves `.lean` ou des bundles `repro.json`).

---

## 1. Protocole client

### Endpoint

- **`POST /submit`** : vérifie la signature SSH et les garde-fous, puis met la soumission en file (`status: "pending"`).
- **`GET /status/<submission_id>`** : renvoie le statut courant (`pending`, `accepted` avec `commit_sha`, ou `rejected` avec `reason`).

### Format de la requête `POST /submit`

```json
{
  "github_user": "alice-researcher",
  "problem_id": "CS-0001",
  "payload": {
    "contribution_type": "milestone",
    "milestone_id": "CS-0001.M1",
    "models_or_engines": ["local-solver"],
    "summary": "Compact verifiable result summary (20+ chars)...",
    "payload": { "...": "..." }
  },
  "timestamp": 1764936000,
  "nonce": "9f86d081884c7d659a2feaa0c55ad015",
  "signature": "-----BEGIN SSH SIGNATURE-----\n...\n-----END SSH SIGNATURE-----\n"
}
```

### Signature (`ssh-keygen -Y sign -n unsolvedscience`)

1. Construire le **JSON canonique** de l'enveloppe **sans** le champ `signature` : clés triées récursivement (`sort_keys=True`), séparateurs compacts `(",", ":")`, encodage UTF-8.
2. Signer exactement ces octets avec votre clé privée SSH (clé publique présente sur `https://github.com/<github_user>.keys`, `ed25519` recommandé, `rsa` >= 2048 bits accepté) :

```bash
ssh-keygen -Y sign -f ~/.ssh/id_ed25519 -n unsolvedscience canonical.json
```

3. Envoyer l'enveloppe complétée avec le contenu de `canonical.json.sig` dans le champ `"signature"`.

### Exemple en une commande (`scripts/submit.sh`)

```bash
./scripts/submit.sh <github_user> <PROBLEM_ID> ./my_submission.json ~/.ssh/id_ed25519
```

Réponse (`202 Accepted`) :

```json
{
  "submission_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending",
  "status_url": "https://submit.unsolvedscience.org/status/550e8400-e29b-41d4-a716-446655440000",
  "github_user": "alice-researcher",
  "problem_id": "CS-0001",
  "key_type": "ssh-ed25519"
}
```

Suivi du statut :

```bash
curl -s https://submit.unsolvedscience.org/status/550e8400-e29b-41d4-a716-446655440000
```

---

## 2. Sécurité et garde-fous

- **Identité GitHub** : récupération de `https://github.com/<github_user>.keys` (cache KV 1 heure). Vérification cryptographique pure Web Crypto (`ssh-ed25519` prioritaire, `ssh-rsa` >= 2048 bits accepté) dans le namespace obligatoire `unsolvedscience`.
- **Anti-rejeu** : `timestamp` refusé au-delà de +/- 10 minutes ; chaque `nonce` est à usage unique (mémorisé en KV).
- **Âge du compte GitHub** : les comptes de moins de **7 jours** sont rejetés (`403`).
- **Taille maximale** : corps limité à `256 KiB` par défaut (`413` au-delà).
- **Rate limit** : `200` requêtes par heure et par compte GitHub (`429`).
- **Validation du catalogue** : `problem_id` doit exister dans le catalogue public (`400` sinon).
- **Déduplication exacte** : un payload identique pour le même `problem_id` (hash SHA-256 canonique) est rejeté (`409`).
- **Revue par lot** — Le workflow d’ingestion prépare une PR pour cinq soumissions au maximum par passage. Les vérifieurs habituels, le triage, les revues humaines nécessaires et le plafond commun de fusion automatique s’appliquent à la PR entière. Les auteurs restent identifiés par leur champ github_handle vérifié par SSH. Le workflow sur main atteste la branche et le SHA exacts avant l’ouverture de la PR. Toute modification invalide cette attestation.
- Une soumission valide reste en attente pendant la revue. Le passage suivant confirme la fusion et le contenu sur main avant de déclarer une acceptation. Une fermeture sans fusion entraîne un rejet. Les clés dérivées des identifiants de file permettent de retrouver les PR en cours et de reprendre une publication interrompue. Conserver les branches de lot jusqu’au rapprochement.

---

## 3. Tester localement

### Tests unitaires (sans déploiement)

```bash
# 1. Tests du Worker Cloudflare (génère de vraies clés Ed25519 & RSA avec ssh-keygen)
node --test submit-api/test/*.test.mjs

# 2. Tests Python du script d'ingestion par lot (PR groupée et suivi de la revue)
python tests/test_ingest_submissions.py
```

### Lancer le Worker en local avec `wrangler dev`

```bash
cd submit-api
npx wrangler d1 execute unsolved-submissions --local --file=schema.sql
npx wrangler dev --var INGEST_API_TOKEN:dev-local-token
```

Dans un autre terminal :

```bash
SUBMIT_API_URL=http://127.0.0.1:8787/submit \
  ./scripts/submit.sh <votre-handle-github> CS-0001 ./my_submission.json ~/.ssh/id_ed25519
```

---

## 4. Mise en place manuelle (Cloudflare + GitHub Actions)

Aucune ressource n'est déployée automatiquement par cette PR. Pour activer l'API en production :

1. **Créer le namespace KV et la base D1 Cloudflare** :
   ```bash
   cd submit-api
   npx wrangler kv namespace create SUBMIT_KV
   npx wrangler kv namespace create SUBMIT_KV --preview
   npx wrangler d1 create unsolved-submissions
   ```
2. **Renseigner les identifiants** retournés (`id`, `preview_id`, `database_id`) dans `submit-api/wrangler.jsonc`.
3. **Appliquer le schéma D1** en production :
   ```bash
   npx wrangler d1 execute unsolved-submissions --remote --file=schema.sql
   ```
4. **Configurer les secrets du Worker** :
   ```bash
   npx wrangler secret put INGEST_API_TOKEN    # secret aléatoire partagé avec GitHub Actions
   npx wrangler secret put GITHUB_API_TOKEN    # optionnel, lecture seule pour relever le quota api.github.com
   ```
5. **Déployer le Worker** (et associer une route DNS comme `submit.unsolvedscience.org`) :
   ```bash
   npx wrangler deploy
   ```
6. **Configurer les secrets GitHub Actions** dans les réglages du dépôt pour `.github/workflows/ingest.yml` :
   - `INGEST_API_URL` : URL de base du Worker (ex. `https://submit.unsolvedscience.org`).
   - `INGEST_API_TOKEN` : même secret que celui configuré dans le Worker.
   - `INGEST_GITHUB_TOKEN` est facultatif. Le jeton intégré nécessite l’autorisation de créer des PR et les vérifications peuvent attendre une approbation. Pour un déclenchement autonome, utiliser au besoin un jeton limité au dépôt, avec écriture des contenus et des PR et lecture des exécutions Actions.

> **État du déploiement (2026-12)** : le Worker `unsolved-submit-api` est déployé sur `https://submit.unsolvedscience.org` (domaine personnalisé déclaré dans `submit-api/wrangler.jsonc`). Les identifiants KV / D1 de production y sont commités (ce ne sont pas des secrets). Les secrets `INGEST_API_URL` et `INGEST_API_TOKEN` sont configurés ; pour faire pivoter le token, relancer `wrangler secret put INGEST_API_TOKEN` puis `gh secret set INGEST_API_TOKEN`.
