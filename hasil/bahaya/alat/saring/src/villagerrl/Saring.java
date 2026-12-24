package villagerrl;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.gametest.framework.GameTestSequence;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.EntityTypeTags;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobCategory;
import net.minecraft.world.entity.item.PrimedTnt;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.npc.villager.Villager;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Saringan bahaya: semua jenis mob, semua blok, dan sumber luka lain di game dihadapkan ke villager satu per satu.
 * Tiap villager punya kurungan sendiri dari barrier. Yang mati langsung dihidupkan lagi (health penuh) dan dihitung.
 */
public class Saring implements ModInitializer {
  static final int LANTAI = -60, X0 = 3008, Z0 = 3008, ULANG = Integer.getInteger("saring.ulang", 3);
  static final int LAMA = Integer.getInteger("saring.tick", 6000);

  static final List<Block> ALAS = List.of(Blocks.GRASS_BLOCK, Blocks.SOUL_SOIL, Blocks.SAND, Blocks.FARMLAND, Blocks.NETHERRACK, Blocks.END_STONE,
      Blocks.CRIMSON_NYLIUM, Blocks.CLAY, Blocks.BEDROCK);

  static class Sel {
    String jenis, apa, varian = "";
    int ulang;
    long mulai;
    Villager villager;
    final Map<String, float[]> luka = new TreeMap<>();   // sumber -> kali, total luka, tick pertama, mati
  }

  final Map<Entity, Sel> semua = new LinkedHashMap<>();
  PrintWriter hasil;

  @Override
  public void onInitialize() {
    Registry.register(BuiltInRegistries.TEST_FUNCTION, Identifier.fromNamespaceAndPath("villagerrl-saring", "saring"), this::saring);
    ServerLivingEntityEvents.AFTER_DAMAGE.register((e, sumber, awal, kena, blok) -> catat(e, sumber, kena, false));
    ServerLivingEntityEvents.ALLOW_DEATH.register((e, sumber, besar) -> {
      if (!semua.containsKey(e)) return true;
      catat(e, sumber, besar, true);
      e.setHealth(e.getMaxHealth());
      return false;
    });
  }

  void catat(Entity e, DamageSource s, float besar, boolean mati) {
    Sel c = semua.get(e);
    if (c == null || besar <= 0) return;
    String nama = s.getMsgId() + (s.getEntity() == null ? "" : ":" + EntityType.getKey(s.getEntity().getType()).getPath());
    float[] x = c.luka.computeIfAbsent(nama, k -> new float[] {0, 0, e.level().getGameTime() - c.mulai, 0});
    x[0]++;
    x[1] += besar;
    if (mati) x[3]++;
  }

  void saring(GameTestHelper test) {
    ServerLevel level = test.getLevel();
    try {
      hasil = new PrintWriter(Files.newBufferedWriter(Path.of(System.getProperty("saring.out"))));
    } catch (IOException e) {
      throw new IllegalStateException(e);
    }
    hasil.println("jenis,apa,varian,ulang,sumber,kali,luka,tick_pertama,mati,akhir");
    for (String g : List.of("spawn_mobs false", "advance_time false", "advance_weather false", "fire_spread_radius_around_player 0", "mob_drops false")) {
      cmd(level, "gamerule " + g);
    }
    cmd(level, "difficulty normal");
    cmd(level, "time set 18000");
    cmd(level, "forceload add %d %d %d %d".formatted(X0 - 16, Z0 - 16, X0 + 239, Z0 + 239));
    cmd(level, "forceload add %d %d %d %d".formatted(X0 + 240, Z0 - 16, X0 + 495, Z0 + 239));
    cmd(level, "forceload add %d %d %d %d".formatted(X0 - 16, Z0 + 240, X0 + 239, Z0 + 495));
    cmd(level, "forceload add %d %d %d %d".formatted(X0 + 240, Z0 + 240, X0 + 495, Z0 + 495));
    biome(level);

    List<EntityType<?>> mob = new ArrayList<>();
    Set<String> bukan = new TreeSet<>();
    for (EntityType<?> t : BuiltInRegistries.ENTITY_TYPE) {
      Entity e = t == EntityType.ENDER_DRAGON ? null : t.create(level, EntitySpawnReason.COMMAND);
      if (e instanceof Mob) mob.add(t); else bukan.add(nama(t));
    }
    System.out.printf("[saring] %d jenis mob diuji, bukan mob: %s%n", mob.size(), bukan);

    List<BlockState> blok = new ArrayList<>();
    for (Block b : BuiltInRegistries.BLOCK) {
      if (b == Blocks.NETHER_PORTAL || b == Blocks.END_PORTAL || b == Blocks.END_GATEWAY) continue;   // pindah dimensi, bukan luka
      blok.add(b.defaultBlockState());
      BlockState ujung = b.getStateDefinition().getPossibleStates().getLast();   // mis. semak beri yang sudah berbuah
      if (ujung != b.defaultBlockState()) blok.add(ujung);
    }
    System.out.printf("[saring] %d blok, %d keadaan%n", BuiltInRegistries.BLOCK.size(), blok.size());

    GameTestSequence s = test.startSequence().thenIdle(100).thenExecute(() -> {
      int n = 0;
      if (LAMA > 0) for (EntityType<?> t : mob) for (int u = 0; u < ULANG; u++) arena(level, t, u, n++);
      System.out.printf("[saring] %d arena mob jadi%n", n);
    }).thenIdle(LAMA).thenExecute(() -> tutup(level, "mob"));
    int isi = 1024;   // 32 x 32 kurungan sekali jalan
    for (int a = 0; a < blok.size(); a += isi) {
      List<BlockState> bagian = blok.subList(a, Math.min(blok.size(), a + isi));
      s = s.thenIdle(5).thenExecute(() -> {
        for (int i = 0; i < bagian.size(); i++) kurungan(level, bagian.get(i), i);
      });
      for (int k = 0; k < 40; k++) {   // didorong pelan tiap 10 tick, karena sebagian blok cuma melukai yang bergerak
        s = s.thenIdle(10).thenExecute(() -> semua.keySet().forEach(v ->
            v.push(level.getRandom().nextDouble() * 0.2 - 0.1, 0, level.getRandom().nextDouble() * 0.2 - 0.1)));
      }
      s = s.thenExecute(() -> tutup(level, "blok"));
    }
    s.thenIdle(5).thenExecute(() -> lain(level)).thenIdle(700).thenExecute(() -> {
      tutup(level, "lain");
      hasil.close();
      System.out.println("[saring] SELESAI");
    }).thenSucceed();
  }

  /** Kotak 9 x 9 x 6 dari barrier: villager di satu sisi, mob di sisi lain. Mob air dapat kotak berair. */
  void arena(ServerLevel level, EntityType<?> t, int ulang, int n) {
    BlockPos o = new BlockPos(X0 + n % 20 * 24, LANTAI, Z0 + n / 20 * 24);
    boolean air = t.is(EntityTypeTags.AQUATIC);
    kotak(level, o, 9, 6);
    if (air) isi(level, o, 9, 2, Blocks.WATER.defaultBlockState());
    Sel c = baru(level, o.offset(2, 0, 4), "mob", nama(t), ulang);
    c.varian = air ? "air" : "darat";
    Entity e = t.spawn(level, o.offset(6, 0, 4), EntitySpawnReason.COMMAND);
    if (e instanceof Mob m) m.setPersistenceRequired();
  }

  /** Kurungan 3 x 3: villager dijatuhkan ke atas satu lapis blok yang diuji. */
  void kurungan(ServerLevel level, BlockState b, int i) {
    BlockPos o = new BlockPos(X0 + i % 32 * 5, LANTAI, Z0 + i / 32 * 5);
    kotak(level, o, 3, 4);
    for (Block alas : ALAS) {   // sebagian blok cuma bisa ada di atas tanah tertentu, mis. api jiwa dan semak beri
      if (b.canSurvive(level, o)) break;
      isi(level, o.below(), 3, 1, alas.defaultBlockState());
    }
    isi(level, o, 3, 1, b);
    Sel c = baru(level, o.offset(1, 1, 1), "blok", BuiltInRegistries.BLOCK.getKey(b.getBlock()).getPath(), 0);
    c.varian = b == b.getBlock().defaultBlockState() ? "bawaan" : "ujung";
  }

  void lain(ServerLevel level) {
    String[] apa = {"petir", "creeper", "tnt", "anvil", "pasir", "jatuh-4", "jatuh-8", "jatuh-12", "jatuh-16", "jatuh-20", "jatuh-24", "tenggelam", "berdesakan"};
    for (int i = 0; i < apa.length; i++) {
      for (int u = 0; u < 5; u++) {
        BlockPos o = new BlockPos(X0 + i * 24, LANTAI, Z0 + u * 24), p = o.offset(1, 0, 1);
        kotak(level, o, 3, 30);
        Sel c = baru(level, p, "lain", apa[i], u);
        switch (apa[i]) {
          case "petir" -> EntityType.LIGHTNING_BOLT.spawn(level, p, EntitySpawnReason.EVENT);
          case "creeper" -> ((Creeper) EntityType.CREEPER.spawn(level, o.offset(2, 0, 2), EntitySpawnReason.COMMAND)).ignite();
          case "tnt" -> level.addFreshEntity(new PrimedTnt(level, o.getX() + 2.5, o.getY(), o.getZ() + 2.5, null));
          case "anvil" -> level.setBlockAndUpdate(p.above(10), Blocks.ANVIL.defaultBlockState());
          case "pasir" -> {
            isi(level, o.above(6), 3, 2, Blocks.SAND.defaultBlockState());
          }
          case "tenggelam" -> isi(level, o, 3, 30, Blocks.WATER.defaultBlockState());
          case "berdesakan" -> {
            for (int k = 0; k < 30; k++) EntityType.VILLAGER.spawn(level, p, EntitySpawnReason.COMMAND);
          }
          default -> c.villager.teleportTo(p.getX() + 0.5, p.getY() + Integer.parseInt(apa[i].substring(6)), p.getZ() + 0.5);
        }
      }
    }
  }

  Sel baru(ServerLevel level, BlockPos p, String jenis, String apa, int ulang) {
    Sel c = new Sel();
    c.jenis = jenis;
    c.apa = apa;
    c.ulang = ulang;
    c.mulai = level.getGameTime();
    c.villager = EntityType.VILLAGER.spawn(level, p, EntitySpawnReason.COMMAND);
    c.villager.setAge(0);
    semua.put(c.villager, c);
    return c;
  }

  void tutup(ServerLevel level, String jenis) {
    int kena = 0;
    for (Sel c : semua.values()) {
      Villager v = c.villager;
      String akhir = !v.isRemoved() ? "ada" : v.getRemovalReason().toString().toLowerCase(Locale.ROOT);
      if (!c.luka.isEmpty() || !akhir.equals("ada")) kena++;
      if (c.luka.isEmpty()) hasil.printf("%s,%s,%s,%d,,0,0,,0,%s%n", c.jenis, c.apa, c.varian, c.ulang, akhir);
      c.luka.forEach((s, x) -> hasil.printf(Locale.ROOT, "%s,%s,%s,%d,%s,%.0f,%.1f,%.0f,%.0f,%s%n", c.jenis, c.apa, c.varian, c.ulang, s, x[0], x[1], x[2], x[3], akhir));
    }
    hasil.flush();
    System.out.printf("[saring] %s: %d villager, %d kena luka%n", jenis, semua.size(), kena);
    semua.clear();
    List<Entity> buang = new ArrayList<>();
    for (Entity e : level.getAllEntities()) if (e.getX() > X0 - 40 && e.getZ() > Z0 - 40) buang.add(e);
    buang.forEach(Entity::discard);
    for (BlockPos p : BlockPos.betweenClosed(X0 - 1, LANTAI, Z0 - 1, X0 + 490, LANTAI + 31, Z0 + 490)) {
      if (!level.getBlockState(p).isAir()) level.setBlock(p, Blocks.AIR.defaultBlockState(), 18);
    }
  }

  static void kotak(ServerLevel level, BlockPos o, int lebar, int tinggi) {
    for (BlockPos p : BlockPos.betweenClosed(o.offset(-1, -1, -1), o.offset(lebar, tinggi, lebar))) {
      boolean dalam = p.getX() >= o.getX() && p.getX() < o.getX() + lebar && p.getZ() >= o.getZ() && p.getZ() < o.getZ() + lebar
          && p.getY() >= o.getY() && p.getY() < o.getY() + tinggi;
      level.setBlock(p, (dalam ? Blocks.AIR : p.getY() < o.getY() ? Blocks.BEDROCK : Blocks.BARRIER).defaultBlockState(), 18);
    }
  }

  static void isi(ServerLevel level, BlockPos o, int lebar, int tinggi, BlockState b) {
    // 2 | 16: tetangganya nggak dikabari, jadi blok yang butuh tanah nggak langsung rontok
    boolean jatuh = b.is(Blocks.SAND);
    for (BlockPos p : BlockPos.betweenClosed(o, o.offset(lebar - 1, tinggi - 1, lebar - 1))) level.setBlock(p, b, jatuh ? 3 : 18);
  }

  /** Monster yang memang muncul alami di biome yang punya desa. */
  static void biome(ServerLevel level) {
    Map<String, Set<String>> muncul = new TreeMap<>();
    level.registryAccess().lookupOrThrow(Registries.BIOME).listElements().forEach(b -> {
      if (b.tags().noneMatch(t -> t.location().getPath().startsWith("has_structure/village_"))) return;
      for (MobCategory k : MobCategory.values()) {
        b.value().getMobSettings().getMobs(k).unwrap().forEach(m ->
            muncul.computeIfAbsent(b.key().identifier().getPath(), x -> new TreeSet<>()).add(nama(m.value().type()) + "=" + m.weight()));
      }
    });
    muncul.forEach((b, m) -> System.out.printf("[biome] %s: %s%n", b, String.join(" ", m)));
  }

  static String nama(EntityType<?> t) {
    return EntityType.getKey(t).getPath();
  }

  static void cmd(ServerLevel level, String c) {
    level.getServer().getCommands().performPrefixedCommand(level.getServer().createCommandSourceStack(), c);
  }
}
