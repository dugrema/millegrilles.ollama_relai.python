import asyncio
import binascii
import datetime
import logging
import json

import math
import gzip
import nacl
import os
import tempfile
import httpx
import openai
import pydantic
import zlib
from typing import Optional, TypedDict

import tiktoken
from cryptography.x509 import ExtensionNotFound
from langchain_community.document_loaders import PyPDFLoader
from multibase import multibase
from openai import AsyncClient as OpenaiAsyncClient
from pypdf.errors import PdfStreamError

from millegrilles_messages.Filehost import FilehostConnection
from millegrilles_messages.bus.PikaChannel import MilleGrillesPikaChannel
from millegrilles_messages.bus.PikaQueue import MilleGrillesPikaQueueConsumer, RoutingKey
from millegrilles_messages.chiffrage.ChiffrageUtils import generer_info_chiffrage
from millegrilles_messages.chiffrage.DechiffrageUtils import dechiffrer_bytes_secrete
from millegrilles_messages.chiffrage.Mgs4 import CipherMgs4WithSecret, DecipherMgs4
from millegrilles_messages.messages import Constantes
from millegrilles_messages.messages.CleCertificat import CleCertificat
from millegrilles_messages.messages.MessagesModule import MessageWrapper
from millegrilles_messages.messages.cle_entree import TAILLE_CLE_SECRETE
from millegrilles_ollama_relai.OllamaContext import OllamaContext
from millegrilles_ollama_relai.Structs import get_property_int, get_property_text, get_property_float, SummaryText
from millegrilles_ollama_relai.Util import conditional_convert_to_png, decode_base64_nopad, cleanup_json_output, \
    encode_image_to_data_uri


CONST_ACTION_SUMMARY = 'leaseForSummary'
CONST_JOB_SUMMARY_TEXT = 'summaryText'
CONST_JOB_SUMMARY_IMAGE = 'summaryImage'
CONST_CHAR_MULTIPLIER = 4.0
CONST_SUMMARY_NUM_PREDICT = 6144


def chiffrer_job_document(clecert: CleCertificat, doc: dict) -> dict:
    """
    Chiffrer un document de job pour les workers (boucle locale vers les queues de taches).

    V2 (D-027): les entrees de cle sont des entrees V2 canoniques dans la map `clesV2`
    (cle X25519 independante du certificat, OID 1.2.3.4.7), signees avec la cle Ed25519
    de l'emetteur (keyId, domaines=[]). Remplace `Mgs4.chiffrer_document_cles` (retire de
    la lib): l'ancien scheme (cle publique ephemere dans la map `cles`, cle derivee
    d'Ed25519) n'est plus supporte par `DecipherMgs4.from_info`.
    """
    secret_key = os.urandom(TAILLE_CLE_SECRETE)
    cipher = CipherMgs4WithSecret(secret_key)

    cleartext = json.dumps(doc).encode('utf-8')
    compression = None
    if len(cleartext) > 200:
        # Compress with deflate
        compression = 'deflate'
        cleartext = zlib.compress(cleartext)

    ciphertext = cipher.update(cleartext)
    ciphertext += cipher.finalize()

    encrypted_job = {
        'data_chiffre': multibase.encode('base64', ciphertext).decode('utf-8')[1:],
        'nonce': multibase.encode('base64', cipher.header).decode('utf-8')[1:],
        'format': 'mgs4',
    }
    if compression:
        encrypted_job['compression'] = compression

    # Entrees de cle V2 pour les destinataires (map clesV2) — l'emetteur est
    # l'instance elle-meme (jobs de loopback vers ses propres workers).
    info_chiffrage = generer_info_chiffrage(
        secret_key, None, None, None, None,
        [clecert.enveloppe],
        sender_ed25519_privee=clecert.private_key,
        domaines=[])
    encrypted_job.update(info_chiffrage)

    return encrypted_job


def dechiffrer_job_document(clecert: CleCertificat, job: dict) -> dict:
    """
    Dechiffrer un document de job produit par `chiffrer_job_document`.

    L'emetteur est l'instance elle-meme (loopback): la cle publique Ed25519 de son
    certificat sert a la verification du keyId des entrees clesV2.
    """
    sender_ed25519_pub = clecert.enveloppe.certificat.public_key()
    decipher = DecipherMgs4.from_info(clecert, job, sender_ed25519_pub)

    contenu_chiffre = multibase.decode('m' + job['data_chiffre'])
    contenu = decipher.update(contenu_chiffre)
    contenu += decipher.finalize()

    compression = job.get('compression')
    if compression == 'deflate':
        contenu = zlib.decompress(contenu)
    elif compression in ('gz', 'gzip'):
        contenu = gzip.decompress(contenu)

    return json.loads(contenu)


def chiffrer_bytes_secrete_v2(cle_secrete: bytes, cleartext) -> dict:
    """
    Chiffrer des octets/texte avec une cle secrete (format MGS4).

    Remplace `Mgs4.chiffrer_mgs4_bytes_secrete` (retire de la lib) — meme format
    sur le fil (EncryptedDocument: ciphertext_base64 + nonce + format + compression).
    """
    if isinstance(cleartext, str):
        # Convert to bytes
        cleartext = cleartext.encode('utf-8')

    cipher = CipherMgs4WithSecret(cle_secrete)

    compression = None
    if len(cleartext) > 200:
        # Compress with deflate
        compression = 'deflate'
        cleartext = zlib.compress(cleartext)

    ciphertext = cipher.update(cleartext)
    ciphertext += cipher.finalize()

    cipherinfo = {
        'ciphertext_base64': binascii.b2a_base64(ciphertext, newline=False).decode('utf-8'),
        'nonce': binascii.b2a_base64(cipher.header, newline=False).decode('utf-8'),
        'format': 'mgs4',
    }
    if compression:
        cipherinfo['compression'] = compression

    return cipherinfo


class FileInformation(TypedDict):
    job_type: Optional[str]
    lease_action: str
    tuuid: Optional[str]
    fuuid: str
    user_id: Optional[str]
    language: str
    domain: str
    cuuids: Optional[list[str]]
    metadata: Optional[dict]
    mimetype: Optional[str]
    version: Optional[dict]
    key: Optional[dict]
    tmp_file: Optional[tempfile.NamedTemporaryFile]
    image_tmp_file: Optional[tempfile.NamedTemporaryFile]
    media: Optional[dict]
    image_file: Optional[dict]


class Processor:

    def __init__(self, context: OllamaContext, attachment_handler: FilehostConnection, task_name: str, task_properties: dict):
        self.__logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        self.__context: OllamaContext = context
        self.__attachment_handler: FilehostConnection = attachment_handler
        self.__stop_event = asyncio.Event()
        self.__stop_thread_holder: Optional[asyncio.Task] = None

        # Channels and semaphores for job handling
        self.__main_channel: Optional[MilleGrillesPikaChannel] = None
        self.__worker_channels: Optional[list[MilleGrillesPikaChannel]] = None
        self.__fetch_event = asyncio.Event()
        self.__connection_in_error = False  # Used to disable work and test the connection again
        worker_count = get_property_int(task_properties['params'], 'workers') or 1
        self.__workers_busy = asyncio.BoundedSemaphore(value=worker_count)

        # Configuration from CoreTopology
        self.__task_name: str = task_name
        self.__task_properties: dict = task_properties
        self.__params = task_properties['params']

        # Individual parameters
        self.__fetch_batch_size = 5
        self.__api_url: str = 'https://localhost:8000/v1'
        self.__api_tls_method: str = 'mtls'
        self.__context_length = 16384
        self.__temperature = 1.0
        self.__supports_vision = False
        self.__model = 'NONAME'
        self.__document_prompt = 'Describe this document.'
        self.__image_prompt = "Describe this image."

    @property
    def routing_action_work(self):
        return f'task_{self.__task_name}_work'

    async def setup(self):
        self.__logger.info(f"Setting up DocumentIndexing task {self.__task_name} with params {self.__params}...")
        await self.__set_up_mq()

        api_url = get_property_text(self.__params, 'url')
        if api_url is None:
            raise Exception("API URL not configured")
        self.__api_url = api_url

        document_prompt = get_property_text(self.__params, 'prompt_documents')
        if not document_prompt:
            raise Exception("Document prompt is not configured")
        self.__document_prompt = document_prompt

        image_prompt = get_property_text(self.__params, 'prompt_images')
        if not image_prompt:
            raise Exception("Image prompt is not configured")
        self.__image_prompt = image_prompt

        # Optional properties with default
        self.__fetch_batch_size = get_property_int(self.__params, 'batchsize') or 5
        self.__context_length = get_property_int(self.__params, 'context')
        self.__temperature = get_property_float(self.__params, 'temperature') or 1.0
        self.__supports_vision = get_property_int(self.__params, 'vision') == 1
        self.__model = get_property_text(self.__params, 'model')
        self.__api_tls_method = get_property_text(self.__params, 'tls_method') or 'mtls'

    async def __stop_thread(self):
        await self.__context.wait()
        self.__stop_thread_holder = None    # Self cleanup
        self.__stop_event.set()
        # Release all threads
        self.__fetch_event.set()

    async def run(self):
        # Start all tasks
        self.__logger.debug(f"Running task processor {self.__task_name}")
        self.__stop_thread_holder = asyncio.create_task(self.__stop_thread())   # Sets the stop event

        # Work threads
        asyncio.create_task(self.__job_fetch_thread())

        while not self.__stop_event.is_set():
            self.__logger.debug(f"Still running task {self.__task_name}")
            try:
                await self.__repair_connection()
                if not self.__connection_in_error:
                    self.__fetch_event.set()    # Fetches new jobs
                await asyncio.wait_for(self.__stop_event.wait(), 30)
            except asyncio.TimeoutError:
                pass

        # Stop processing
        if self.__main_channel:
            await self.__main_channel.stop_consuming()
            await self.__context.bus_connector.remove_channel(self.__main_channel)
            self.__main_channel = None

        if self.__worker_channels:
            for channel in self.__worker_channels:
                await channel.stop_consuming()
                await self.__context.bus_connector.remove_channel(channel)
            self.__worker_channels = None

        if self.__stop_thread_holder:
            self.__stop_thread_holder.cancel("Stopping")

    async def stop(self):
        self.__logger.debug(f"Stopping task processor {self.__task_name}")
        self.__stop_event.set()

    async def __disable_work(self):
        self.__connection_in_error = True
        # Stop processing work
        channels = self.__worker_channels
        if channels:
            self.__worker_channels = None
            for channel in channels:
                await channel.stop_consuming()
                await self.__context.bus_connector.remove_channel(channel)

    async def __repair_connection(self):
        if not self.__connection_in_error:
            return

        # Run a dummy query against the API to test for presence
        client = self.get_client()
        try:
            _response = await client.responses.create(
                model=self.__model,
                instructions='This is a connection test.',
                temperature=self.__temperature,
                input='This is a connection test. Just reply with OK.',
            )
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            self.__logger.warning("API connection still in error: %s" % e)
            return
        except:
            self.__logger.warning("API connection still in error, unhandled exception during test")
            return

        # Connection fixed
        self.__connection_in_error = False
        if not self.__worker_channels:
            await self.__set_up_workers()
        self.__logger.info("API connection restored")

    async def __job_fetch_thread(self):
        while not self.__stop_event.is_set():
            # Potential flood of new fuuids, wait a few seconds before starting to process
            await self.__context.wait(5)
            if self.__stop_event.is_set():
                return  # Stopping
            self.__fetch_event.clear()  # Reset flag

            try:
                if not self.__workers_busy.locked():  # Only get new jobs if at least one worker is idle
                    self.__logger.debug(f"Task {self.__task_name} fetching new jobs")
                    await self.__query_batch()
                else:
                    self.__logger.debug(f"Task {self.__task_name} all workers busy, not fetching new jobs")
            except:
                self.__logger.exception("Error fetching batch of documents")

            await self.__fetch_event.wait()

    async def __set_up_mq(self):
        # Initialize queue that listens to external events

        # Set-up the new fuuid listener, triggers job queries
        q_instance = MilleGrillesPikaQueueConsumer(
            self.__context,
            self.__on_newfuuid_event,
            f'ollama_relai/task_{self.__task_name}_triggers',
            auto_delete=True,
            arguments={'x-message-ttl': 5_000}
        )
        q_instance.add_routing_key(RoutingKey(
            Constantes.SECURITE_PUBLIC, 'evenement.filecontroler.filehostNewFuuid'))
        q_channel = MilleGrillesPikaChannel(self.__context, prefetch_count=1)
        q_channel.add_queue(q_instance)
        self.__main_channel = q_channel
        await self.__context.bus_connector.add_channel(q_channel)
        await q_channel.start_consuming()

        # Set up worker q and all consumers
        await self.__set_up_workers()

    async def __set_up_workers(self):
        worker_count = get_property_int(self.__params, 'workers') or 1
        self.__logger.debug(f"DocumentIndexing task {self.__task_name} worker count: {worker_count}")

        channels = list()
        # Set-up worker queues
        for _ in range(worker_count):
            q_instance = MilleGrillesPikaQueueConsumer(
                self.__context,
                self.__on_work,
                f'ollama_relai/task_{self.__task_name}_workers',
                auto_delete=True,
                arguments={'x-message-ttl': 120_000}
            )

            q_instance.add_routing_key(RoutingKey(
                Constantes.SECURITE_PRIVE,
                f'commande.ollama_relai.{self.routing_action_work}'
            ))

            q_channel = MilleGrillesPikaChannel(self.__context, prefetch_count=1)
            q_channel.add_queue(q_instance)

            # Add to bus
            channels.append(q_channel)
            await self.__context.bus_connector.add_channel(q_channel)

            # Ensure we start consuming (required when doing hot-refresh of configuration)
            await q_channel.start_consuming()

        self.__worker_channels = channels

    async def __on_newfuuid_event(self, message: MessageWrapper):
        # Authorization check
        enveloppe = message.certificat
        try:
            roles = enveloppe.get_roles
        except ExtensionNotFound:
            roles = list()

        message_type = message.routing_key.split('.')[0]
        domain = message.routage['domaine']
        action = message.routage['action']
        estampille = message.estampille

        # Fuuid event messages expire after 10 seconds (or 5 seconds on queue)
        expired_timestamp = (datetime.datetime.now() - datetime.timedelta(seconds=10)).timestamp()
        if estampille < expired_timestamp:
            return None  # Ignore

        if message_type == 'evenement':
            if domain == 'filecontroler' and action == 'filehostNewFuuid' and 'filecontroler' in roles:
                self.__logger.debug(f"Task {self.__task_name} new fuuid received: {message.parsed.get('fuuid')}")

                # Trigger a new job fetch from GrosFichiers
                self.__fetch_event.set()

        return None

    async def __on_work(self, message: MessageWrapper):
        # Authorization check
        enveloppe = message.certificat
        try:
            roles = enveloppe.get_roles
        except ExtensionNotFound:
            roles = list()

        message_type = message.routing_key.split('.')[0]
        action = message.routage['action']
        estampille = message.estampille

        # Volatile messages expire after 90 seconds
        expired_timestamp = (datetime.datetime.now() - datetime.timedelta(seconds=90)).timestamp()
        if estampille < expired_timestamp:
            return None  # Ignore

        if message_type == 'commande':
            if action == self.routing_action_work and 'ollama_relai' in roles:
                self.__logger.debug(f"Task {self.__task_name} new work received")
                try:
                    async with self.__workers_busy:  # Used to keep track on number of busy workers, not block
                        await self.__process_work_item(message.parsed)
                except FatalRunSummaryException as e:
                    if e.tuuid and e.fuuid:
                        self.__logger.exception(f"Fatal error processing work item, cancelling tuuid:{e.tuuid} fuuid:{e.fuuid}")
                        await self.__cancel_job(e.tuuid, e.fuuid)
                    else:
                        self.__logger.exception(f"Fatal error processing work item, no information to cancel: {e}")
                except:
                    self.__logger.exception("Error processing work item")

                # Set the fetch event - still waits 5 seconds, so if any worker not busy by then we get a job fetch
                self.__fetch_event.set()

                return None
            else:
                self.__logger.debug(f"Task {self.__task_name} unhandled action received: {action}")
        else:
            self.__logger.debug(f"Task {self.__task_name} unhandled message type received: {message_type}")

        return None

    async def __query_batch(self):
        producer = await self.__context.get_producer()

        try:
            filehost_id = self.__context.filehost.filehost_id
        except AttributeError:
            # Filehost not loaded yet, wait and retry
            await self.__context.wait(5)
            filehost_id = self.__context.filehost.filehost_id

        if not filehost_id:
            self.__logger.warning(f"No filehost id provided, skipping document indexing")
            return

        # Get the batch
        command = {"batch_size": self.__fetch_batch_size, "filehost_id": filehost_id}
        try:
            response = await producer.command(command, Constantes.DOMAINE_GROS_FICHIERS, CONST_ACTION_SUMMARY,
                                              Constantes.SECURITE_PROTEGE, timeout=60)
        except asyncio.TimeoutError:
            self.__logger.warning(f"Timeout on {CONST_ACTION_SUMMARY}, will retry")
            return

        parsed = response.parsed
        if parsed['ok'] is not True:
            if parsed.get('code') == 404:
                self.__logger.debug("No files available")
                return
            self.__logger.warning("Error retrieving batch of files: %s" % parsed)
        elif parsed.get('code') == 1:
            self.__logger.debug(f"No more files to process for {CONST_ACTION_SUMMARY} on filehost_id {filehost_id}")
            return

        # Parse batch file and insert on queue per item
        leases = parsed['leases']

        self.__logger.debug(f"Received batch of {len(leases)} files for {CONST_ACTION_SUMMARY} from filehost_id:{filehost_id}")

        for lease in leases:

            # Put encrypted job on work queue
            try:
                encrypted_job = self.__prepare_job(parsed, lease)
            except JobPreparationException as e:
                if e.tuuid and e.fuuid:
                    await self.__cancel_job(e.tuuid, e.fuuid)
                else:
                    self.__logger.error("Preparation exception on job and unable to get tuuid/fuuid to cancel: %s" % e)
                continue
            except asyncio.TimeoutError:
                self.__logger.warning(f"Timeout on submitting job, will retry")
                return

            await producer.command(encrypted_job, 'ollama_relai', self.routing_action_work, Constantes.SECURITE_PRIVE, nowait=True)

        pass

    def __prepare_job(self, message, lease) -> dict:
        secret_keys: list = message['secret_keys']

        metadata = lease.get('metadata')
        version = lease.get('version')
        cuuids = lease.get('cuuids')
        tuuid: Optional[str] = lease.get('tuuid')
        fuuid: Optional[str] = None

        cle_id = None
        mimetype = lease.get('mimetype')
        if version:
            fuuid = version['fuuid']
            cle_id = version.get('cle_id')
            mimetype = mimetype or version.get('mimetype')

        if not fuuid:
            raise Exception("Unandled job type - no fuuid")

        if metadata and not cle_id:
            cle_id = cle_id or metadata.get('cle_id') or metadata.get('ref_hachage_bytes')
        cle_id = cle_id or fuuid

        # V2 (CleSecreteSerialisee, D-033): identification par keyId (ou valeur cle_id
        # legacy pour les cles V1 — formats disjoints, A1)
        key = None
        for k in secret_keys:
            if (k.get('keyId') or k.get('cle_id')) == cle_id:
                key = k
                break
        if key is None:
            self.__logger.warning(f"Missing key for fuuid {fuuid}, canceling")
            raise JobPreparationException(tuuid, fuuid)

        image_file = None
        media = lease.get('media')
        if mimetype == 'application/pdf' or mimetype.startswith('text/'):
            job_type = CONST_JOB_SUMMARY_TEXT
        elif mimetype.startswith('image/'):
            job_type = CONST_JOB_SUMMARY_IMAGE
        else:
            self.__logger.info(f"Unsupported mimetype {mimetype} for fuuid {fuuid}, canceling")
            raise JobPreparationException(tuuid, fuuid)

        try:
            # Check to find a webp fuuid, will be smaller and easier to digest
            images = media['images']
            webp_img = [m for m in images.keys() if m.startswith('image/webp')].pop()
            image_file = images[webp_img]
            image_file['fuuid'] = image_file['hachage']
        except (AttributeError, IndexError, TypeError):
            pass

        self.__logger.debug("Lease:\n%s", lease)
        # V2 (CleSecreteSerialisee, D-033): secret_base64; fallback V1 legacy
        secret_b64 = key.get('secret_base64') or key['cle_secrete_base64']
        secret_key: bytes = multibase.decode('m' + secret_b64)
        decrypted_metadata = json.loads(dechiffrer_bytes_secrete(secret_key, metadata))

        info: FileInformation = {
            'job_type': job_type,
            'lease_action': CONST_ACTION_SUMMARY,
            'tuuid': lease.get('tuuid'),
            'fuuid': fuuid,
            'user_id': lease['user_id'],
            'language': 'en_US',
            'domain': Constantes.DOMAINE_GROS_FICHIERS,
            'cuuids': cuuids,
            'metadata': decrypted_metadata,
            'mimetype': lease.get('mimetype'),
            'version': lease.get('version'),
            'key': key,
            'tmp_file': None,
            'image_tmp_file': None,
            'media': lease.get('media'),
            'image_file': image_file,
        }

        # Encrypt the contents to put in a queue (V2 clesV2 entries — voir
        # chiffrer_job_document; loopback vers les queues de cette instance)
        # TODO - figure out a way to encrypt for all ollama_relai instances
        encrypted_job = chiffrer_job_document(self.__context.signing_key, info)

        return encrypted_job

    async def __process_work_item(self, job: dict):
        self.__logger.debug("Processing work item\n%s", job)
        signing_key = self.__context.signing_key
        try:
            # Decrypt job document (V2 clesV2 entries; l'emetteur est l'instance elle-meme)
            decrypted_job: FileInformation = await asyncio.to_thread(
                dechiffrer_job_document, signing_key, job)
            self.__logger.debug("Decrypted job\n%s" % decrypted_job)
        except KeyError:
            # Pas d'entree de cle pour ce fingerprint — job destine a une autre
            # instance (multi-instance) ou au maitre des cles. Ignorer: la location
            # expirera et la job sera retentee.
            self.__logger.debug("No key entry for this instance, skipping job")
            return
        except (nacl.exceptions.RuntimeError, ValueError):
            # Decryption didn't work, likely the job was encrypted for a different process (different key).
            # This error has nothing to do with the file encryption. The job should be retried when the file lease expires.
            self.__logger.exception(
                f"Error decrypting job info for fuuid:{job.get('fuuid')} (wrong key?) - will retry")
            return

        has_media = False

        fuuid = decrypted_job['fuuid']
        try:
            # V2 (CleSecreteSerialisee, D-033): secret_base64; fallback V1 legacy
            secret_key_str = decrypted_job['key'].get('secret_base64') or decrypted_job['key']['cle_secrete_base64']
            # filename = decrypted_job['metadata']['nom']

            file_to_download, image_file_to_download = await self.__get_files_to_download(decrypted_job)
            has_media = file_to_download or image_file_to_download

            with tempfile.NamedTemporaryFile(mode='wb+') as tmp_file:
                if file_to_download:
                    await self.__download_file(fuuid, secret_key_str, file_to_download, tmp_file)
                    tmp_file.seek(0)    # Reposition for reading open handle
                    decrypted_job['tmp_file'] = tmp_file

                if image_file_to_download:
                    with tempfile.NamedTemporaryFile(mode='wb+') as tmp_img_file:
                        file_size = await self.__download_file(fuuid, secret_key_str, image_file_to_download, tmp_img_file)
                        tmp_img_file.seek(0)    # Reposition for reading open handle
                        decrypted_job['image_tmp_file'] = tmp_img_file

                        # Pre-process decrypted file image
                        try:
                            image_mimetype = job['image_file']['mimetype']
                        except (AttributeError, KeyError):
                            image_mimetype = 'image/webp'
                        async with self.__context.convert_image_semaphore:  # Limit memory usage (loads all in RAM)
                            await conditional_convert_to_png(image_mimetype, tmp_img_file, file_size)
                        tmp_img_file.seek(0)

                        summary = await self.__run_summarize_file(decrypted_job, tmp_file, tmp_img_file)
                else:
                    summary = await self.__run_summarize_file(decrypted_job, tmp_file)

                self.__logger.debug("Summary:\n%s", summary)

        except nacl.exceptions.RuntimeError:
            tuuid = decrypted_job.get('tuuid')
            if tuuid:
                self.__logger.exception(
                    f"Error during decryption of files for fuuid {fuuid} CANCELLING")
                # await self.__cancel_job('tuuid', job['fuuid'])
                raise FatalRunSummaryException(tuuid, fuuid)
            else:
                self.__logger.exception(
                    f"Error during decryption of files for fuuid {fuuid}, also missing tuuid, unable to cancel")
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            self.__logger.warning("OpenAI API error, disabling work queue on MQ: %s", e)
            if self.__logger.isEnabledFor(logging.DEBUG):
                self.__logger.exception("OpenAI API full error")
            # This is a connection error, link is down
            await self.__disable_work()
        except openai.BadRequestError as e:
            if e.status_code == 400:
                if has_media:
                    # This error may be because the media cannot be processed
                    # Check if audio/image are in the body of the error - if yes, this cannot be retried
                    content: str = e.message
                    if 'audio' in content and 'image' in content:
                        tuuid = decrypted_job.get('tuuid')
                        raise FatalRunSummaryException(tuuid, fuuid)
            raise e
        except:
            self.__logger.exception("Error processing files")

    async def __get_files_to_download(self, job: FileInformation) -> (Optional[dict], Optional[dict]):
        file_to_download = None
        image_file_to_download = job.get('image_file')
        key = job['key']
        version = job['version']

        # Special case - a PDF file will have both image and original file
        mimetype = job['mimetype']
        override_get_original = mimetype in ['application/pdf']

        # Combine version and key to ensure legacy decryption info is available
        if image_file_to_download is None or override_get_original:
            # This is a standard file, use legacy key fallback approach
            file_to_download = version.copy()
            nonce = file_to_download.get('nonce') or key.get('nonce')
            if nonce is None:
                header = file_to_download.get('header') or key.get('header')
                nonce = header[1:]

            # Override the nonce to ensure the proper value is used
            file_to_download['nonce'] = nonce

            # info_decryption.update(job['key'])
            file_to_download['format'] = file_to_download.get('format') or key.get(
                'format') or 'mgs4'  # Default format
        else:
            # This is an attached/generated file, e.g. media
            try:
                nonce = image_file_to_download['nonce']
            except KeyError:
                nonce = image_file_to_download['header'][1:]

            # Override the nonce to ensure the proper value is used
            image_file_to_download['nonce'] = nonce

            # info_decryption.update(job['key'])
            image_file_to_download['format'] = image_file_to_download.get('format') or key.get(
                'format') or 'mgs4'  # Default format

        return file_to_download, image_file_to_download

    async def __download_file(self, fuuid: str, secret_key_str: str, file_to_download: dict, tmp_file: tempfile.TemporaryFile) -> int:
        # For media encoded thumbnails/images, need to stick to file_to_download
        try:
            async with self.__context.download_semaphore: # Limit number of simultaneous downloads
                filesize = await self.__attachment_handler.download_decrypt_file(
                    secret_key_str, file_to_download, tmp_file)
            self.__logger.debug(f"Downloaded {filesize} bytes for file {fuuid}")
            return filesize
        except* asyncio.CancelledError:
            raise Exception(f"Error downloading fuuid {fuuid}, will retry")

    async def __cancel_job(self, tuuid: str, fuuid: str):
        self.__logger.debug(f"Canceling job on fuuid {fuuid}")
        command = {'tuuid': tuuid, 'fuuid': fuuid}
        producer = await self.__context.get_producer()
        await producer.command(command, Constantes.DOMAINE_GROS_FICHIERS, "fileSummary",
                               Constantes.SECURITE_PROTEGE, timeout=45)

    async def __run_summarize_file(
            self,
            job: FileInformation,
            tmp_file: Optional[tempfile.NamedTemporaryFile],
            image_tmp_file: Optional[tempfile.NamedTemporaryFile()] = None
    ) -> SummaryText:
        # Make sure to get the encryption information first to send the results to GrosFichiers, avoids working for nothing.

        # Ensure file pointers are reset
        if tmp_file:
            tmp_file.seek(0)
        if image_tmp_file:
            image_tmp_file.seek(0)

        summary = await self.summarize_file(job, tmp_file, image_tmp_file)

        await self.__submit_summary(job, summary)

        return summary

    async def __submit_summary(self, job: FileInformation, summary: SummaryText):
        key = job['key']
        # V2 (CleSecreteSerialisee, D-033): secret_base64/keyId; fallback V1 legacy
        secret_key: bytes = decode_base64_nopad(key.get('secret_base64') or key['cle_secrete_base64'])
        key_id = key.get('keyId') or key.get('cle_id')
        cleartext_summary = json.dumps({"comment": f"{summary.title}\n\n{summary.summary}"})
        encrypted_summary = chiffrer_bytes_secrete_v2(secret_key, cleartext_summary)
        encrypted_summary['cle_id'] = key_id

        if summary.labels:
            cleartext_tags = json.dumps({"tags": summary.labels})
            encrypted_tags = chiffrer_bytes_secrete_v2(secret_key, cleartext_tags)
            encrypted_tags['cle_id'] = key_id
        else:
            encrypted_tags = None

        # Send result as new comment for file
        summary_command = {
            'tuuid': job['tuuid'],
            'fuuid': job['version']['fuuid'],
            'comment': encrypted_summary,
            'tags': encrypted_tags,
        }

        producer = await self.__context.get_producer()
        for _ in range(5):
            try:
                await producer.command(summary_command, Constantes.DOMAINE_GROS_FICHIERS, "fileSummary",
                                       Constantes.SECURITE_PROTEGE, timeout=45)
                break
            except asyncio.TimeoutError:
                self.__logger.warning("Timeout sending summary result, will retry")
                await self.__context.wait(5)


    def get_client(self) -> OpenaiAsyncClient:
        configuration = self.__context.configuration
        connection_url = self.__api_url
        if connection_url.lower().startswith('https://'):
            if self.__api_tls_method == 'mtls':
                # Use a millegrille certificate authentication
                cert = (configuration.private_cert_path, configuration.key_path)
                # params = {'verify': configuration.ca_path, 'cert': cert}
                ssl_context = self.__context.ssl_client_context
            elif self.__api_tls_method == 'external':
                ssl_context = True
                cert = None
            elif self.__api_tls_method == 'nocheck':
                ssl_context = False
                cert = None
            else:
                raise Exception(f'Unsupported TLS method: {self.__api_tls_method}')
        else:
            ssl_context = False
            cert = None

        httpx_client = httpx.AsyncClient(verify=ssl_context, cert=cert)
        return OpenaiAsyncClient(http_client=httpx_client, base_url=connection_url, api_key="DUMMY")

    async def summarize_file(self, job: FileInformation,
                             tmp_file: tempfile.NamedTemporaryFile,
                             image_tmp_file: tempfile.NamedTemporaryFile,
                             noformat=False) -> SummaryText:
        client = self.get_client()
        job_type = job['job_type']
        language = job['language']

        token_padding = 768

        if job_type == CONST_JOB_SUMMARY_TEXT and tmp_file:
            tmp_file.seek(0)
            effective_context = self.__context_length
            if self.__supports_vision and image_tmp_file:
                # Also add image, can help with PDFs that have no text content
                image_tmp_file.seek(0)
                image_uri = await asyncio.to_thread(encode_image_to_data_uri, image_tmp_file, 'image/png')
                # image_content = await asyncio.to_thread(image_tmp_file.read)
                image_tmp_file.seek(0)
                # images = [image_content]
                effective_context -= 1024  # Give enough space for the image
            else:
                # images = None
                image_uri = None

            system_prompt, command_prompt = await self.format_text_prompt(
                self.__document_prompt,
                language,
                effective_context,
                CONST_SUMMARY_NUM_PREDICT,
                job['mimetype'],
                tmp_file
            )
            content = [{'type': 'input_text', 'text': command_prompt}]
            if image_uri:
                content.append({'type': 'input_image', 'image_url': image_uri})
            input_history = [{'role': 'user', 'content': content}]

        elif job_type == CONST_JOB_SUMMARY_IMAGE:
            try:
                mimetype: str = job['image_file']['mimetype']
            except (TypeError, KeyError):
                mimetype = 'image/png'  # Image either supported or already png - see fn conditional_convert_to_png()

            if not image_tmp_file:
                image_tmp_file = tmp_file
                try:
                    mimetype: str = job['mimetype']
                except (AttributeError, KeyError):
                    mimetype = 'image/png'  # Image either supported or already png
            if not image_tmp_file:
                ValueError('No image to review')

            image_tmp_file.seek(0)
            system_prompt, command_prompt = self.format_image_prompt(language)

            image_uri = await asyncio.to_thread(encode_image_to_data_uri, image_tmp_file, mimetype)
            input_history = [{
                'role': 'user',
                'content': [
                    {'type': 'input_text', 'text': command_prompt},
                    {'type': 'input_image', 'image_url': image_uri},
                ]
            }]
        else:
            raise ValueError(f"Unsupported job type: {job_type}")

        for i in range(3):
            if i > 0:
                self.__logger.debug("Resubmitting\n%s", input_history[1:])
            response = await client.responses.create(
                model=self.__model,
                instructions=system_prompt,
                max_output_tokens=CONST_SUMMARY_NUM_PREDICT,
                temperature=self.__temperature,
                input=input_history,
            )

            if response.status != 'completed':
                raise Exception(f"Error response, status {response.status}")

            result_text = response.output_text
            self.__logger.debug("Output text: %s", result_text)

            content = cleanup_json_output(result_text)
            self.__logger.debug("JSON content: %s", content)
            try:
                summary = SummaryText.model_validate_json(content)
                break
            except pydantic.ValidationError as ve:
                self.__logger.warning("Error validating response: %s", ve)
                validation_error = str(ve)
                input_history.append({
                    'role': 'user',
                    'content': result_text
                })
                input_history.append({
                    'role': 'user',
                    'content': f'Pydantic reported a validation error, this may be due to unreported schema changes. Check the error and try again.\n{validation_error}'
                })
                pass

        self.__logger.debug("Summary: %s", summary)
        return summary

    def format_image_prompt(self, language: str):
        system_prompt = self.__image_prompt + f"""

## Output format

The output is validated with this Pydantic schema: {SummaryText.model_fields}

## Personalized information

   * User language: {language}

You **MUST** reply in the user's language.
        """
        command_prompt = f"Describe this image. Make sure your response is in proper **JSON** formatting. It **MUST** begin with {{ and end with }}."

        return system_prompt, command_prompt

    async def format_text_prompt(
            self,
            system_prompt: str,
            language: str,
            context_len: int,
            completion_len: int,
            mimetype: str,
            tmp_file: tempfile.NamedTemporaryFile) -> (str, str):
        encoding = tiktoken.encoding_for_model("text-embedding-3-small")

        system_prompt = system_prompt + f"""

## Output format

The output is validated with this Pydantic schema: {SummaryText.model_fields}

## Personalized information

    * User language: {language}

You **MUST** reply in the user's language.
        """

        char_multiplier = CONST_CHAR_MULTIPLIER

        if mimetype == 'application/pdf':
            extraction_kwargs = {'strict': False}
            loader = PyPDFLoader(tmp_file.name, mode="single", extraction_kwargs=extraction_kwargs)
            try:
                document_list = await asyncio.to_thread(loader.load)
            except (AttributeError, PdfStreamError) as e:
                raise FatalSummaryException(e)
            content = document_list[0].page_content

        elif mimetype.startswith('text/'):
            content = await asyncio.to_thread(tmp_file.read, char_multiplier * context_len)
            try:
                content = content.decode('utf-8')
            except UnicodeDecodeError as e:
                raise FatalSummaryException(e)

        else:
            raise ValueError(f"Unsupported document mimetype: {mimetype}")

        command_prompt = f"""
    <Document>\n{content}\n</Document>

    Make sure your response is in proper **JSON** formatting. It **MUST** begin with {{ and end with }}.
    """

        # Trim content
        system_prompt_len = len(encoding.encode(system_prompt))
        free_space = context_len - system_prompt_len - completion_len
        try:
            encoded_content = encoding.encode(content)
            encoded_content_len = len(encoded_content)
        except ValueError:
            # Unable to encode, using estimate
            encoded_content = None
            encoded_content_len = int(math.floor(len(content) / CONST_CHAR_MULTIPLIER))

        if encoded_content_len > free_space:
            try:
                # Truncate tokens,
                if encoded_content:
                    encoded_content = encoded_content[0:free_space]
                    content = encoding.decode(encoded_content)
                else:
                    free_chars = int(free_space * CONST_CHAR_MULTIPLIER)
                    content = content[0:free_chars]
                self.__logger.info(
                    f"Truncated document to {free_space} tokens ({len(content)} chars). Initial len:{len(system_prompt + command_prompt)}")
                # Prepare a new prompt with truncated output
                command_prompt = f"<Document>\n{content}\n</Document>"
            except IndexError:
                self.__logger.debug(f"Document not truncated, len: {len(content)}/{context_len}")
        else:
            if encoded_content:
                self.__logger.debug(
                    f"Document not truncated, {len(encoded_content) + system_prompt_len}/{context_len} tokens ({len(system_prompt + command_prompt)} chars)")
            else:
                self.__logger.debug(f"Document not truncated, ({len(system_prompt + command_prompt)} chars)")
            # break

        tmp_file.seek(0)

        return system_prompt, command_prompt


class JobPreparationException(Exception):

    def __init__(self, tuuid: Optional[str], fuuid: Optional[str], *args, **kwargs):
        super().__init__(args, kwargs)
        self.tuuid = tuuid
        self.fuuid = fuuid


class FatalSummaryException(Exception):
    pass

class FatalRunSummaryException(Exception):

    def __init__(self, tuuid: Optional[str], fuuid: Optional[str], *args, **kwargs):
        super().__init__(args, kwargs)
        self.tuuid = tuuid
        self.fuuid = fuuid
